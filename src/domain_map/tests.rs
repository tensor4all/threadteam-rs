use super::*;
use crate::places::tests::{epyc_nps1, xeon_llc_is_node};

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
    let (node, domain, perf_class) = placer.keys_of(5);
    assert!(!node.is_unknown() && !domain.is_unknown() && !perf_class.is_unknown());
    assert_eq!(r.places().len(), 1);
    assert_eq!(r.places()[0].node, node);
    assert_eq!(r.places()[0].domain, domain);
    assert_eq!(r.places()[0].perf_class, perf_class);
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

/// A split child's map reports the CPUs its members inherited from the parent,
/// not a re-placement under the next level's `proc_bind` (threadteam-rs#116).
#[test]
fn child_reports_inherited_member_places_not_re_placement() {
    // 4 NUMA nodes x 24 CPUs, default [Threads] and [Auto, Close].
    let nodes: Vec<(usize, Vec<usize>)> = (0..4)
        .map(|n| (n, (n * 24..(n + 1) * 24).collect()))
        .collect();
    let t = Topology::from_sets(None, Some(nodes), None, None).unwrap();
    let placer = Placer::new(
        t.clone(),
        &[Places::Threads],
        &[ProcBind::Auto, ProcBind::Close],
        DomainLevel::NumaDomain,
    );
    // 48 > 24: Auto resolves to Spread (12 participants per node).
    let root = placer.root_on(t.cpus(), ProcBind::Auto, 48);
    assert_eq!(root.domains().len(), 4);
    assert!(root.places().iter().all(|p| p.domain_width == 12));

    // Leading child of 24 inherits 12 on node 0 and 12 on node 1 (not 24 on node 0).
    let kid0 = placer.child(&root, 0, 24);
    assert_eq!(kid0.places().len(), 24);
    assert_eq!(kid0.domains(), &root.domains()[0..2]);
    assert_eq!(kid0.pin(), &Pin::Unpinned);
    for i in 0..24 {
        let p = kid0.places()[i];
        let parent_p = root.places()[i];
        assert_eq!((p.node, p.domain), (parent_p.node, parent_p.domain));
        assert_eq!(p.domain_width, 12);
        assert_eq!(p.domain_rank, i % 12);
        assert_eq!(kid0.domain_index(i), Some(i / 12));
    }
    assert_eq!(kid0.domain_index(24), None);

    // Second child of 24 inherits 12 on node 2 and 12 on node 3, in first-appearance order.
    let kid1 = placer.child(&root, 24, 24);
    assert_eq!(kid1.domains(), &root.domains()[2..4]);
    for i in 0..24 {
        let p = kid1.places()[i];
        let parent_p = root.places()[24 + i];
        assert_eq!((p.node, p.domain), (parent_p.node, parent_p.domain));
        assert_eq!(p.domain_width, 12);
        assert_eq!(p.domain_rank, i % 12);
        assert_eq!(kid1.domain_index(i), Some(i / 12));
    }

    // Grandchild straddling the boundary inherits 6 on node 0 and 6 on node 1.
    let grand = placer.child(&kid0, 6, 12);
    assert_eq!(grand.domains(), &root.domains()[0..2]);
    for i in 0..12 {
        let p = grand.places()[i];
        let parent_p = root.places()[6 + i];
        assert_eq!((p.node, p.domain), (parent_p.node, parent_p.domain));
        assert_eq!(p.domain_width, 6);
        assert_eq!(p.domain_rank, i % 6);
        assert_eq!(grand.domain_index(i), Some(i / 6));
    }

    // Grandchild wholly inside node 0 reports one domain of width 12.
    let inside = placer.child(&kid0, 0, 12);
    assert_eq!(inside.domains(), &[root.domains()[0]]);
    assert!(inside.places().iter().all(|p| p.domain_width == 12));
}

/// Children and prefixes of an unplaced parent (off Linux, `Unpinned`, or
/// `TooFew`) have no per-participant placement to inherit, so every `start`
/// offset and nesting depth shares the pool's cached `unknown(width)`
/// resolution instead of allocating one per `(start, depth)` (threadteam-rs#110).
#[test]
fn unplaced_children_and_prefixes_share_unknown_resolution() {
    let t = xeon_llc_is_node();
    let placer = placer(&t, Places::Threads, ProcBind::Close);
    let too_few = placer.root_on(&[0, 1], ProcBind::Close, 4);
    assert_eq!(too_few.pin(), &Pin::TooFew);

    for parent in [placer.unknown(4), too_few] {
        let u1 = placer.unknown(1);
        let c0 = placer.child(&parent, 0, 1);
        let c3 = placer.child(&parent, 3, 1);
        let grand = placer.child(&c3, 0, 1);
        assert!(Arc::ptr_eq(&c0, &u1));
        assert!(Arc::ptr_eq(&c3, &u1));
        assert!(Arc::ptr_eq(&grand, &u1));
        assert!(c3.inherited().is_none());
        assert_eq!(c3.pin(), &Pin::Unpinned);
        assert_eq!(c3.domains(), &[DomainKey::UNKNOWN]);

        let u2 = placer.unknown(2);
        assert!(Arc::ptr_eq(&placer.child(&parent, 0, 2), &u2));
        assert!(Arc::ptr_eq(&placer.child(&parent, 2, 2), &u2));
        assert!(Arc::ptr_eq(&placer.prefix(&parent, 2), &u2));
        assert!(u2.places().iter().all(|p| p.perf_class.is_unknown()));
    }
}

#[test]
fn participant_place_reports_perf_class_and_children_inherit_it() {
    // 4 P-cores (0..4) and 4 E-cores (4..8) in one node/domain.
    let t = Topology::from_sets(None, Some(vec![(0, (0..8).collect())]), None, None)
        .unwrap()
        .with_perf_classes(vec![(0..4).collect(), (4..8).collect()])
        .unwrap();
    let placer = placer(&t, Places::Threads, ProcBind::Close);
    let mask: Vec<usize> = (0..8).collect();
    let root = placer.root_on(&mask, ProcBind::Close, 6);
    assert_eq!(root.places().len(), 6);
    for i in 0..4 {
        assert_eq!(root.places()[i].perf_class.rank(), Some(0));
    }
    for i in 4..6 {
        assert_eq!(root.places()[i].perf_class.rank(), Some(1));
    }
    assert!(root.places()[0].perf_class < root.places()[4].perf_class);
    assert!(root.places()[4].perf_class < PerfClass::UNKNOWN);

    // Child and prefix preserve per-participant perf_class.
    let child = placer.child(&root, 3, 3);
    assert_eq!(child.places()[0].perf_class.rank(), Some(0));
    assert_eq!(child.places()[1].perf_class.rank(), Some(1));
    assert_eq!(child.places()[2].perf_class.rank(), Some(1));

    let pref = placer.prefix(&root, 5);
    assert_eq!(pref.places()[3].perf_class.rank(), Some(0));
    assert_eq!(pref.places()[4].perf_class.rank(), Some(1));

    // Unplaced regions report `PerfClass::UNKNOWN`.
    assert!(placer
        .unknown(4)
        .places()
        .iter()
        .all(|p| p.perf_class == PerfClass::UNKNOWN));
    assert_eq!(serial_map().places()[0].perf_class, PerfClass::UNKNOWN);
}
