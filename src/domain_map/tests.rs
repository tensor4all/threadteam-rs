use super::*;
use crate::places::tests::{epyc_nps1, xeon_llc_is_node, xeon_snc2};

fn placer(t: &Topology, kind: Places, bind: ProcBind) -> Placer {
    Placer::new(t.clone(), &[kind], &[bind], DomainLevel::NumaDomain)
}

/// The domain key of OS CPU `cpu`, derived without the placer: the index of
/// the cache domain that holds it.
fn domain_of(t: &Topology, cpu: usize) -> DomainKey {
    let i = t
        .cache_domains()
        .iter()
        .position(|d| d.cpus().contains(&cpu))
        .unwrap();
    DomainKey(i as u32)
}

/// The CPUs `assign` gives participants `0..width` over `list` (the full
/// partition, the leader on place 0), a place filled one CPU per participant
/// in ascending order; `None` when a place has fewer CPUs than participants.
fn filled(list: &PlaceList, mask: &[usize], policy: Policy, width: usize) -> Option<Vec<usize>> {
    let mut used = vec![0usize; list.len()];
    (0..width)
        .map(|i| {
            let a = assign(policy, list.full(), 0, width, i).unwrap();
            let pos = *list.place(a.place).get(used[a.place])?;
            used[a.place] += 1;
            Some(mask[pos])
        })
        .collect()
}

#[test]
fn the_map_reports_the_cpus_the_placement_pins() {
    for t in [xeon_llc_is_node(), epyc_nps1()] {
        let mask = t.cpus().to_vec();
        for kind in [Places::Cores, Places::LlCaches, Places::NumaDomains] {
            let list = kind.resolve(&t, &mask).unwrap();
            let p = list.len();
            for (bind, policy) in [
                (ProcBind::Close, Policy::Close),
                (ProcBind::Spread, Policy::Spread),
            ] {
                let placer = placer(&t, kind.clone(), bind);
                for width in 2..=2 * p + 3 {
                    let r = placer.root_on(&mask, bind, width);
                    assert_eq!(r.places().len(), width);
                    assert!(r.domain_index(width).is_none());
                    let Some(cpus) = filled(&list, &mask, policy, width) else {
                        // A place holds fewer CPUs than its participants:
                        // nothing is pinned, and the map says so.
                        assert_eq!(r.pin(), &Pin::TooFew);
                        assert_eq!(r.domains(), &[DomainKey::UNKNOWN]);
                        continue;
                    };
                    // One CPU per participant, never stacked.
                    let mut distinct = cpus.clone();
                    distinct.sort_unstable();
                    distinct.dedup();
                    assert_eq!(distinct.len(), width);
                    assert_eq!(cpus[0], mask[0]);
                    let pinned: Box<[u16]> = cpus.iter().map(|&c| c as u16).collect();
                    assert_eq!(r.pin(), &Pin::Cpus(pinned));
                    let doms: Vec<DomainKey> = cpus.iter().map(|&c| domain_of(&t, c)).collect();
                    let mut first = Vec::new();
                    for d in &doms {
                        if !first.contains(d) {
                            first.push(*d);
                        }
                    }
                    assert_eq!(r.domains(), &first[..]);
                    for i in 0..width {
                        let pp = r.places()[i];
                        assert_eq!(pp.domain, doms[i]);
                        assert!(!pp.node.is_unknown());
                        assert_eq!(r.domains()[r.domain_index(i).unwrap()], doms[i]);
                        let same: Vec<usize> = (0..width).filter(|&j| doms[j] == doms[i]).collect();
                        assert_eq!(pp.domain_width, same.len());
                        assert_eq!(pp.domain_rank, same.iter().position(|&j| j == i).unwrap());
                    }
                }
            }
        }
    }
}

#[test]
fn close_t_gt_p_ranks_in_domain_and_unknown_map_is_one_domain() {
    // EPYC, 4 CCXs, Close over 8 threads: two consecutive participants per CCX.
    let t = epyc_nps1();
    let placer = placer(&t, Places::LlCaches, ProcBind::Close);
    let m = placer.root_on(t.cpus(), ProcBind::Close, 8);
    assert_eq!(m.domains().len(), 4);
    assert_eq!(m.places()[5].domain_rank, 1);
    assert_eq!(m.places()[5].domain_width, 2);
    let u = placer.unknown(3);
    assert_eq!(u.domains(), &[DomainKey::UNKNOWN]);
    assert_eq!(u.places().len(), 3);
    assert_eq!(u.places()[2].domain_rank, 2);
    assert_eq!(u.places()[2].domain_width, 3);
    assert!(u.places()[0].node.is_unknown());
    // One participant at the outermost level pins nobody.
    assert_eq!(
        placer.root_on(t.cpus(), ProcBind::Close, 1).domains(),
        &[DomainKey::UNKNOWN]
    );
    assert_eq!(serial_map().domains(), &[DomainKey::UNKNOWN]);
}

/// `domains()` is in order of first appearance in participant order, not in
/// key order: on a machine whose nodes interleave CPUs, a leader whose mask
/// starts on the second node lists that node's domain first.
#[test]
fn domains_are_in_order_of_first_appearance() {
    let even: Vec<usize> = (0..8).step_by(2).collect();
    let odd: Vec<usize> = (1..8).step_by(2).collect();
    let t = Topology::from_sets(None, Some(vec![(0, even), (1, odd)]), None, None).unwrap();
    let placer = placer(&t, Places::Threads, ProcBind::Close);
    // `taskset -c 1-7`: positions are not OS ids, and `S[0] = 1` is on node 1.
    let mask: Vec<usize> = (1..8).collect();
    let r = placer.root_on(&mask, ProcBind::Close, 7);
    assert_eq!(r.domains().len(), 2);
    assert_eq!(r.domain_index(0), Some(0));
    assert_eq!(r.places()[0].domain, r.domains()[0]);
    assert_eq!(r.places()[1].domain, r.domains()[1]);
    // The leader's domain is the second in key order.
    assert_eq!(r.places()[0].domain, domain_of(&t, 1));
    assert_eq!(domain_of(&t, 1), DomainKey(1));
}

/// A resolution is cached: the same inputs give the same `Arc`, and the
/// children of a placed region are kept by it.
#[test]
fn resolutions_are_cached() {
    let t = xeon_llc_is_node();
    let placer = placer(&t, Places::Threads, ProcBind::Close);
    let a = placer.root_on(t.cpus(), ProcBind::Close, 4);
    let b = placer.root_on(t.cpus(), ProcBind::Close, 4);
    assert!(Arc::ptr_eq(&a, &b));
    let c = placer.root_on(t.cpus(), ProcBind::Close, 2);
    assert!(!Arc::ptr_eq(&a, &c));
    assert!(Arc::ptr_eq(
        &a,
        &placer.root_on(t.cpus(), ProcBind::Close, 4)
    ));
    let kid = placer.child(&a, 2, 2);
    assert!(Arc::ptr_eq(&kid, &placer.child(&a, 2, 2)));
    assert_eq!(kid.places().len(), 2);
    let pre = placer.prefix(&a, 3);
    assert!(Arc::ptr_eq(&pre, &placer.prefix(&a, 3)));
    assert_eq!(pre.places().len(), 3);
    for (p, q) in pre.places().iter().zip(a.places()) {
        assert_eq!(
            (p.node, p.domain, p.domain_rank),
            (q.node, q.domain, q.domain_rank)
        );
        assert_eq!(p.domain_width, 3);
    }
}

#[test]
fn explicit_cpus_cut_the_leaders_mask() {
    let t = Topology::from_sets(
        None,
        Some(vec![(0, (0..4).collect()), (1, (4..8).collect())]),
        None,
        None,
    )
    .unwrap();
    let all: Vec<usize> = (0..8).collect();
    let placer = placer(&t, Places::Threads, ProcBind::Close).with_cpus(&[5, 6, 7]);
    let r = placer.root_on(&all, ProcBind::Close, 3);
    assert_eq!(r.pin(), &Pin::Cpus(Box::new([5, 6, 7])));
    // Wider than the set: nothing is pinned, and it is counted.
    assert_eq!(placer.root_on(&all, ProcBind::Close, 4).pin(), &Pin::TooFew);
    // A leader that holds none of the set is not pinned.
    assert_eq!(
        placer.root_on(&[0, 1], ProcBind::Close, 2).pin(),
        &Pin::Unpinned
    );
}

#[test]
fn a_region_of_one_is_placed_inside_an_explicit_set() {
    let t = Topology::from_sets(
        None,
        Some(vec![(0, (0..4).collect()), (1, (4..8).collect())]),
        None,
        None,
    )
    .unwrap();
    let all: Vec<usize> = (0..8).collect();
    let placer = placer(&t, Places::Threads, ProcBind::Close).with_cpus(&[5, 6, 7]);
    let r = placer.root_on(&all, ProcBind::Close, 1);
    assert_eq!(r.pin(), &Pin::Cpus(Box::new([5])));
    let (node, domain) = placer.keys_of(5);
    assert!(!node.is_unknown() && !domain.is_unknown());
    assert_eq!(r.places().len(), 1);
    assert_eq!(r.places()[0].node, node);
    assert_eq!(r.places()[0].domain, domain);
    assert_eq!(r.domain_index(0), Some(0));
    // The leader holds only part of the set: the lowest CPU it shares with it.
    let r = placer.root_on(&[0, 6, 7], ProcBind::Close, 1);
    assert_eq!(r.pin(), &Pin::Cpus(Box::new([6])));
    // A leader that holds none of the set is not pinned and has no place.
    let r = placer.root_on(&[0, 1], ProcBind::Close, 1);
    assert_eq!(r.pin(), &Pin::Unpinned);
    assert!(r.places()[0].node.is_unknown());
    // A clause of `Unpinned` pins nothing.
    let r = placer.root_on(&all, ProcBind::Unpinned, 1);
    assert_eq!(r.pin(), &Pin::Unpinned);
}

#[test]
fn a_region_of_one_without_a_set_is_not_placed() {
    let t = Topology::from_sets(
        None,
        Some(vec![(0, (0..4).collect()), (1, (4..8).collect())]),
        None,
        None,
    )
    .unwrap();
    let all: Vec<usize> = (0..8).collect();
    let placer = placer(&t, Places::Threads, ProcBind::Close);
    let r = placer.root_on(&all, ProcBind::Close, 1);
    assert_eq!(r.pin(), &Pin::Unpinned);
    assert!(r.places()[0].node.is_unknown());
}

/// Regression for threadteam-rs#116: a child's `places()`, `domains()` and
/// `domain_index()` report its members' actual inherited CPUs, not a
/// re-placement with the next level's binding (`Close` by default). Nested
/// splits (grandchildren and deeper) also inherit from the actual set.
#[test]
fn split_child_reports_inherited_cpus_not_replacement() {
    // 4 NUMA nodes x 24 CPUs (96 CPUs), default `[Places::Threads]` and
    // `[ProcBind::Auto, ProcBind::Close]` with `DomainLevel::NumaDomain`.
    let nodes: Vec<(usize, Vec<usize>)> = (0..4)
        .map(|n| (n, (n * 24..(n + 1) * 24).collect()))
        .collect();
    let t = Topology::from_sets(None, Some(nodes), None, None).unwrap();
    let all: Vec<usize> = (0..96).collect();
    let placer = Placer::new(
        t.clone(),
        &[Places::Threads],
        &[ProcBind::Auto, ProcBind::Close],
        DomainLevel::NumaDomain,
    );

    // Root team of 48: 48 > 24 so `Auto` resolves to `Spread` (stride 2 ->
    // 12 participants per node across all 4 nodes).
    let root = placer.root_on(&all, ProcBind::Auto, 48);
    assert_eq!(root.domains().len(), 4);
    for (k, pp) in root.places().iter().enumerate() {
        let expected_node = NodeKey::from_index(k / 12);
        let expected_domain = DomainKey::from_index(k / 12);
        assert_eq!(pp.node, expected_node, "root participant {k}");
        assert_eq!(pp.domain, expected_domain, "root participant {k}");
        assert_eq!(pp.domain_rank, k % 12, "root participant {k}");
        assert_eq!(pp.domain_width, 12, "root participant {k}");
    }

    // 24-member split: leading child holds participants 0..24 (12 on node 0,
    // 12 on node 1), NOT 24 re-placed onto node 0.
    let leading = placer.child(&root, 0, 24);
    assert_eq!(leading.pin(), &Pin::Unpinned);
    assert_eq!(leading.places().len(), 24);
    assert_eq!(
        leading.domains(),
        &[DomainKey::from_index(0), DomainKey::from_index(1)],
        "leading child must span nodes 0 and 1, not collapse into node 0"
    );
    assert_eq!(
        leading.places()[0].domain_width,
        12,
        "leading child domain_width must be 12 (was 24 before #116)"
    );
    for k in 0..24 {
        let pp = leading.places()[k];
        let expected_node = NodeKey::from_index(k / 12);
        let expected_domain = DomainKey::from_index(k / 12);
        assert_eq!(pp.node, expected_node, "leading participant {k}");
        assert_eq!(pp.domain, expected_domain, "leading participant {k}");
        assert_eq!(pp.domain_rank, k % 12, "leading participant {k}");
        assert_eq!(pp.domain_width, 12, "leading participant {k}");
        assert_eq!(leading.domain_index(k), Some(k / 12));
    }

    // Trailing child holds participants 24..48 (12 on node 2, 12 on node 3),
    // with domains in order of first appearance (node 2 then node 3).
    let trailing = placer.child(&root, 24, 24);
    assert_eq!(
        trailing.domains(),
        &[DomainKey::from_index(2), DomainKey::from_index(3)]
    );
    for k in 0..24 {
        let pp = trailing.places()[k];
        assert_eq!(pp.node, NodeKey::from_index(2 + k / 12));
        assert_eq!(pp.domain, DomainKey::from_index(2 + k / 12));
        assert_eq!(pp.domain_rank, k % 12);
        assert_eq!(pp.domain_width, 12);
        assert_eq!(trailing.domain_index(k), Some(k / 12));
    }

    // Nested splits (grandchildren) inherit from the child's actual set, not
    // from a re-placement:
    // - participants 12..24 of `leading` sit entirely on node 1 (not node 0).
    let gc_node1 = placer.child(&leading, 12, 12);
    assert_eq!(gc_node1.domains(), &[DomainKey::from_index(1)]);
    for (k, pp) in gc_node1.places().iter().enumerate() {
        assert_eq!(pp.node, NodeKey::from_index(1));
        assert_eq!(pp.domain, DomainKey::from_index(1));
        assert_eq!(pp.domain_rank, k);
        assert_eq!(pp.domain_width, 12);
        assert_eq!(gc_node1.domain_index(k), Some(0));
    }

    // - participants 6..18 of `leading` straddle node 0 (6) and node 1 (6).
    let gc_straddle = placer.child(&leading, 6, 12);
    assert_eq!(
        gc_straddle.domains(),
        &[DomainKey::from_index(0), DomainKey::from_index(1)]
    );
    for k in 0..12 {
        let pp = gc_straddle.places()[k];
        assert_eq!(pp.node, NodeKey::from_index(k / 6));
        assert_eq!(pp.domain, DomainKey::from_index(k / 6));
        assert_eq!(pp.domain_rank, k % 6);
        assert_eq!(pp.domain_width, 6);
        assert_eq!(gc_straddle.domain_index(k), Some(k / 6));
    }

    // - great-grandchild 3..9 of `gc_straddle` (3 on node 0, 3 on node 1).
    let ggc = placer.child(&gc_straddle, 3, 6);
    assert_eq!(
        ggc.domains(),
        &[DomainKey::from_index(0), DomainKey::from_index(1)]
    );
    for k in 0..6 {
        let pp = ggc.places()[k];
        assert_eq!(pp.node, NodeKey::from_index(k / 3));
        assert_eq!(pp.domain_rank, k % 3);
        assert_eq!(pp.domain_width, 3);
    }

    // Prefix on a child (`limit`): first 18 of `leading` are 12 on node 0 and
    // 6 on node 1.
    let narrowed = placer.prefix(&leading, 18);
    assert_eq!(
        narrowed.domains(),
        &[DomainKey::from_index(0), DomainKey::from_index(1)]
    );
    assert_eq!(narrowed.places()[0].domain_width, 12);
    assert_eq!(narrowed.places()[12].domain_width, 6);
    assert_eq!(narrowed.places()[12].domain_rank, 0);
}

/// Regression for PR #117 review finding: `child()` must carry the level-`depth`
/// `PlaceList` and project per-member assignments into that level so nested
/// children (grandchildren) and `rebind` (`Exec::proc_bind` on a nested child)
/// resolve against level `key.depth` rather than the ancestor level's grouping.
#[test]
fn grandchild_proc_bind_uses_level_depth_list_and_origin() {
    let t = xeon_snc2(); // 2 sockets, 4 NUMA/L3 domains x 4 CPUs = 16 CPUs
    let all: Vec<usize> = (0..16).collect();

    // 1. Finer -> coarser -> finer: Threads (16) -> NumaDomains (4) -> Threads (16).
    let placer = Placer::new(
        t.clone(),
        &[Places::Threads, Places::NumaDomains, Places::Threads],
        &[ProcBind::Spread, ProcBind::Close, ProcBind::Close],
        DomainLevel::NumaDomain,
    );
    // Root width 8, Spread on Threads: CPUs 0, 2 (node 0), 4, 6 (node 1),
    // 8, 10 (node 2), 12, 14 (node 3), each inheriting a 2-thread subpartition.
    let root = placer.root_on(&all, ProcBind::Spread, 8);
    assert_eq!(root.key.depth, 0);
    assert_eq!(root.list.as_ref().unwrap().len(), 16);

    // Child 0 (depth 1): participants 0..4 (2 on node 0, 2 on node 1).
    let child = placer.child(&root, 0, 4);
    assert_eq!(child.key.depth, 1);
    assert_eq!(
        child.list.as_ref().unwrap().len(),
        4,
        "child list must be level 1 (NumaDomains), not level 0 (Threads)"
    );
    assert_eq!(
        child.inherited(),
        Some((1, Partition { start: 0, len: 2 }, 0))
    );
    // Child still reports actual inherited places (2 on node 0, 2 on node 1).
    assert_eq!(
        child.domains(),
        &[DomainKey::from_index(0), DomainKey::from_index(1)]
    );

    // Grandchild (depth 2): participants 2..4 of child (CPUs 4, 6 on node 1).
    let gc_node1 = placer.child(&child, 2, 2);
    assert_eq!(gc_node1.key.depth, 2);
    assert_eq!(gc_node1.list.as_ref().unwrap().len(), 16);
    assert_eq!(
        gc_node1.inherited(),
        Some((2, Partition { start: 4, len: 4 }, 4))
    );
    // proc_bind(Close) on grandchild: fits inside level-2 Threads [4..8] -> CPUs 4, 5.
    let rebound_close = placer.rebind(&gc_node1, ProcBind::Close, 2);
    assert_eq!(rebound_close.pin(), &Pin::Unpinned);
    assert_eq!(rebound_close.domains(), &[DomainKey::from_index(1)]);
    assert_eq!(
        rebound_close.places(),
        &[
            ParticipantPlace {
                node: NodeKey::from_index(1),
                domain: DomainKey::from_index(1),
                domain_rank: 0,
                domain_width: 2,
            },
            ParticipantPlace {
                node: NodeKey::from_index(1),
                domain: DomainKey::from_index(1),
                domain_rank: 1,
                domain_width: 2,
            },
        ]
    );
    assert_eq!(rebound_close.domain_index(0), Some(0));
    assert_eq!(rebound_close.domain_index(1), Some(0));
    assert_eq!(
        rebound_close
            .assigns
            .as_ref()
            .unwrap()
            .iter()
            .map(|a| a.place)
            .collect::<Vec<_>>(),
        vec![4, 5]
    );
    // proc_bind(Spread) on grandchild: fits inside level-2 Threads [4..8] -> CPUs 4, 6.
    let rebound_spread = placer.rebind(&gc_node1, ProcBind::Spread, 2);
    assert_eq!(rebound_spread.pin(), &Pin::Unpinned);
    assert_eq!(rebound_spread.domains(), &[DomainKey::from_index(1)]);
    assert_eq!(
        rebound_spread
            .assigns
            .as_ref()
            .unwrap()
            .iter()
            .map(|a| a.place)
            .collect::<Vec<_>>(),
        vec![4, 6]
    );

    // Grandchild straddling node 0 and node 1 (participants 1..3 of child):
    // level-1 grouping is NumaDomains (node 0 and node 1), so level-2 origin
    // covers all 8 threads of nodes 0..2 starting at thread 0, not root's [2..6].
    let gc_span = placer.child(&child, 1, 2);
    assert_eq!(
        gc_span.inherited(),
        Some((2, Partition { start: 0, len: 8 }, 0))
    );
    let span_spread = placer.rebind(&gc_span, ProcBind::Spread, 2);
    assert_eq!(span_spread.pin(), &Pin::Unpinned);
    assert_eq!(
        span_spread.domains(),
        &[DomainKey::from_index(0), DomainKey::from_index(1)]
    );
    assert_eq!(
        span_spread.places(),
        &[
            ParticipantPlace {
                node: NodeKey::from_index(0),
                domain: DomainKey::from_index(0),
                domain_rank: 0,
                domain_width: 1,
            },
            ParticipantPlace {
                node: NodeKey::from_index(1),
                domain: DomainKey::from_index(1),
                domain_rank: 0,
                domain_width: 1,
            },
        ]
    );
    assert_eq!(
        span_spread
            .assigns
            .as_ref()
            .unwrap()
            .iter()
            .map(|a| a.place)
            .collect::<Vec<_>>(),
        vec![0, 4]
    );

    // 2. Coarser -> finer -> finest: Sockets (2) -> NumaDomains (4) -> Threads (16).
    let placer_hier = Placer::new(
        t.clone(),
        &[Places::Sockets, Places::NumaDomains, Places::Threads],
        &[ProcBind::Spread, ProcBind::Close, ProcBind::Close],
        DomainLevel::NumaDomain,
    );
    let root = placer_hier.root_on(&all, ProcBind::Spread, 8);
    assert_eq!(root.list.as_ref().unwrap().len(), 2);
    let child1 = placer_hier.child(&root, 4, 4);
    assert_eq!(child1.list.as_ref().unwrap().len(), 4);
    assert_eq!(
        child1.inherited(),
        Some((1, Partition { start: 2, len: 2 }, 2))
    );
    let gc = placer_hier.child(&child1, 0, 2);
    assert_eq!(gc.list.as_ref().unwrap().len(), 16);
    assert_eq!(gc.inherited(), Some((2, Partition { start: 8, len: 8 }, 8)));
    let gc_spread = placer_hier.rebind(&gc, ProcBind::Spread, 2);
    assert_eq!(gc_spread.pin(), &Pin::Unpinned);
    assert_eq!(
        gc_spread.domains(),
        &[DomainKey::from_index(2), DomainKey::from_index(3)]
    );
    assert_eq!(
        gc_spread.places(),
        &[
            ParticipantPlace {
                node: NodeKey::from_index(2),
                domain: DomainKey::from_index(2),
                domain_rank: 0,
                domain_width: 1,
            },
            ParticipantPlace {
                node: NodeKey::from_index(3),
                domain: DomainKey::from_index(3),
                domain_rank: 0,
                domain_width: 1,
            },
        ]
    );
    assert_eq!(
        gc_spread
            .assigns
            .as_ref()
            .unwrap()
            .iter()
            .map(|a| a.place)
            .collect::<Vec<_>>(),
        vec![8, 12]
    );
    let gc_close = placer_hier.rebind(&gc, ProcBind::Close, 2);
    assert_eq!(gc_close.pin(), &Pin::Unpinned);
    assert_eq!(gc_close.domains(), &[DomainKey::from_index(2)]);
    assert_eq!(
        gc_close.places(),
        &[
            ParticipantPlace {
                node: NodeKey::from_index(2),
                domain: DomainKey::from_index(2),
                domain_rank: 0,
                domain_width: 2,
            },
            ParticipantPlace {
                node: NodeKey::from_index(2),
                domain: DomainKey::from_index(2),
                domain_rank: 1,
                domain_width: 2,
            },
        ]
    );
    assert_eq!(
        gc_close
            .assigns
            .as_ref()
            .unwrap()
            .iter()
            .map(|a| a.place)
            .collect::<Vec<_>>(),
        vec![8, 9]
    );

    // 3. Finer -> coarser kept at depth 2: Threads (16) -> NumaDomains (4).
    let placer_coarse = Placer::new(
        t,
        &[Places::Threads, Places::NumaDomains],
        &[ProcBind::Spread, ProcBind::Close],
        DomainLevel::NumaDomain,
    );
    let root = placer_coarse.root_on(&all, ProcBind::Spread, 8);
    let child0 = placer_coarse.child(&root, 0, 4);
    assert_eq!(child0.list.as_ref().unwrap().len(), 4);
    let gc = placer_coarse.child(&child0, 2, 2);
    assert_eq!(gc.list.as_ref().unwrap().len(), 4);
    assert_eq!(gc.inherited(), Some((2, Partition { start: 1, len: 1 }, 1)));
    let gc_close = placer_coarse.rebind(&gc, ProcBind::Close, 2);
    assert_eq!(gc_close.pin(), &Pin::Unpinned);
    assert_eq!(gc_close.domains(), &[DomainKey::from_index(1)]);
    assert_eq!(
        gc_close.places(),
        &[
            ParticipantPlace {
                node: NodeKey::from_index(1),
                domain: DomainKey::from_index(1),
                domain_rank: 0,
                domain_width: 2,
            },
            ParticipantPlace {
                node: NodeKey::from_index(1),
                domain: DomainKey::from_index(1),
                domain_rank: 1,
                domain_width: 2,
            },
        ]
    );
}

/// When a nested child's inherited partition does not fit in its level's place
/// list (missing from that level's explicit list, lost at an intermediate level,
/// or out of bounds in `compute`), `rebind` / `compute` returns `Pin::Unpinned`
/// with one `DomainKey::UNKNOWN` domain.
#[test]
fn grandchild_proc_bind_returns_unpinned_when_partition_does_not_fit() {
    let t = xeon_snc2();
    let all: Vec<usize> = (0..16).collect();

    // 1. Level 2's explicit list covers only CPUs 0..4 (node 0): a grandchild on
    // node 0 fits; a grandchild on node 1 does not fit and rebinds to Unpinned.
    let placer = Placer::new(
        t.clone(),
        &[
            Places::Threads,
            Places::Threads,
            Places::List(vec![vec![0, 1], vec![2, 3]]),
        ],
        &[ProcBind::Spread, ProcBind::Close, ProcBind::Close],
        DomainLevel::NumaDomain,
    );
    let root = placer.root_on(&all, ProcBind::Spread, 8);
    let child0 = placer.child(&root, 0, 4); // CPUs 0, 2 (node 0) and 4, 6 (node 1)

    let gc_fits = placer.child(&child0, 0, 2);
    assert_eq!(
        gc_fits.inherited(),
        Some((2, Partition { start: 0, len: 2 }, 0))
    );
    let fits_rebound = placer.rebind(&gc_fits, ProcBind::Close, 2);
    assert_eq!(fits_rebound.pin(), &Pin::Unpinned);
    assert_eq!(fits_rebound.domains(), &[DomainKey::from_index(0)]);
    assert_eq!(
        fits_rebound.places(),
        &[
            ParticipantPlace {
                node: NodeKey::from_index(0),
                domain: DomainKey::from_index(0),
                domain_rank: 0,
                domain_width: 2,
            },
            ParticipantPlace {
                node: NodeKey::from_index(0),
                domain: DomainKey::from_index(0),
                domain_rank: 1,
                domain_width: 2,
            },
        ]
    );

    let gc_outside = placer.child(&child0, 2, 2);
    assert_eq!(gc_outside.inherited(), None);
    // Without proc_bind, the grandchild still reports its actual inherited CPUs.
    assert_eq!(gc_outside.domains(), &[DomainKey::from_index(1)]);
    // With proc_bind, no level-2 partition exists -> Pin::Unpinned + UNKNOWN.
    let outside_rebound = placer.rebind(&gc_outside, ProcBind::Close, 2);
    assert_eq!(outside_rebound.pin(), &Pin::Unpinned);
    assert_eq!(outside_rebound.domains(), &[DomainKey::UNKNOWN]);
    assert!(outside_rebound
        .places()
        .iter()
        .all(|p| p.node.is_unknown() && p.domain.is_unknown()));

    // 2. Level 1's list does not cover child1 (node 2 & 3), while level 2 is
    // Threads: grandchild must not resurrect an origin from level 0.
    let placer_mid = Placer::new(
        t.clone(),
        &[
            Places::Threads,
            Places::List(vec![vec![0, 1], vec![2, 3]]),
            Places::Threads,
        ],
        &[ProcBind::Spread, ProcBind::Close, ProcBind::Close],
        DomainLevel::NumaDomain,
    );
    let root_mid = placer_mid.root_on(&all, ProcBind::Spread, 8);
    let child1_mid = placer_mid.child(&root_mid, 4, 4);
    assert_eq!(child1_mid.inherited(), None);
    let gc_mid = placer_mid.child(&child1_mid, 0, 2);
    assert_eq!(gc_mid.inherited(), None);
    assert_eq!(gc_mid.domains(), &[DomainKey::from_index(2)]);
    let gc_mid_rebound = placer_mid.rebind(&gc_mid, ProcBind::Close, 2);
    assert_eq!(gc_mid_rebound.pin(), &Pin::Unpinned);
    assert_eq!(gc_mid_rebound.domains(), &[DomainKey::UNKNOWN]);

    // 3. Direct `compute()` contract: an origin partition whose `start + len`
    // exceeds the level-depth list length returns `Pin::Unpinned` + UNKNOWN.
    let placer_oob = Placer::new(
        t,
        &[Places::Threads, Places::NumaDomains],
        &[ProcBind::Spread, ProcBind::Close],
        DomainLevel::NumaDomain,
    );
    let oob = placer_oob.compute(Key {
        mask: MaskKey::from_cpus(all),
        depth: 2,
        origin: Some((Partition { start: 2, len: 4 }, 2)), // 2 + 4 > 4 places
        bind: ProcBind::Close,
        width: 2,
    });
    assert_eq!(oob.pin(), &Pin::Unpinned);
    assert_eq!(oob.domains(), &[DomainKey::UNKNOWN]);
    assert!(oob
        .places()
        .iter()
        .all(|p| p.node.is_unknown() && p.domain.is_unknown()));
}
