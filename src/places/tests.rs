use super::*;

fn r(lo: usize, hi: usize) -> Vec<usize> {
    (lo..=hi).collect()
}

/// Two sockets of 4 cores x 2 hardware threads, one node and one L3 per socket
/// (core `k` of socket `s` is `{8s + k, 8s + k + 4}`).
pub(crate) fn xeon_llc_is_node() -> Topology {
    let cores = (0..2)
        .flat_map(|s| (0..4).map(move |k| vec![8 * s + k, 8 * s + k + 4]))
        .collect();
    Topology::from_sets(
        Some(vec![r(0, 7), r(8, 15)]),
        Some(vec![(0, r(0, 7)), (1, r(8, 15))]),
        Some(vec![r(0, 7), r(8, 15)]),
        Some(cores),
    )
    .unwrap()
}

/// Two sockets of 8 single-thread cores, SNC2 (four nodes of 4 CPUs), the L3
/// reported per socket.
pub(crate) fn xeon_snc2() -> Topology {
    Topology::from_sets(
        Some(vec![r(0, 7), r(8, 15)]),
        Some(vec![
            (0, r(0, 3)),
            (1, r(4, 7)),
            (2, r(8, 11)),
            (3, r(12, 15)),
        ]),
        Some(vec![r(0, 7), r(8, 15)]),
        Some((0..16).map(|c| vec![c]).collect()),
    )
    .unwrap()
}

/// CCX `i` of the EPYC below: cores `8i..8i+8` with SMT siblings `c + 32`.
fn ccx(i: usize) -> Vec<usize> {
    let mut s = r(8 * i, 8 * i + 7);
    s.extend(r(32 + 8 * i, 32 + 8 * i + 7));
    s
}

/// One socket, NPS1 (one node), four 8-core CCXs with SMT.
pub(crate) fn epyc_nps1() -> Topology {
    Topology::from_sets(
        Some(vec![r(0, 63)]),
        Some(vec![(0, r(0, 63))]),
        Some((0..4).map(ccx).collect()),
        Some((0..32).map(|c| vec![c, c + 32]).collect()),
    )
    .unwrap()
}

fn places(t: &Topology, kind: Places) -> PlaceList {
    kind.resolve(t, t.cpus()).unwrap()
}

/// The places of participants `0..t` (the full partition, parent on place 0).
fn on(list: &PlaceList, policy: Policy, t: usize) -> Vec<usize> {
    at(list, policy, 0, t).iter().map(|a| a.place).collect()
}

fn at(list: &PlaceList, policy: Policy, parent: usize, t: usize) -> Vec<Assignment> {
    let mut out = vec![
        Assignment {
            place: usize::MAX,
            partition: Partition { start: 0, len: 0 },
        };
        t
    ];
    assert!(assign_into(policy, list.full(), parent, &mut out));
    out
}

fn part(start: usize, len: usize) -> Partition {
    Partition { start, len }
}

fn subs(a: &[Assignment]) -> Vec<Partition> {
    a.iter().map(|a| a.partition).collect()
}

#[test]
fn proc_bind_policy_leaves_auto_and_unpinned_unresolved() {
    assert_eq!(ProcBind::Primary.policy(), Some(Policy::Primary));
    assert_eq!(ProcBind::Close.policy(), Some(Policy::Close));
    assert_eq!(ProcBind::Spread.policy(), Some(Policy::Spread));
    assert_eq!(ProcBind::Auto.policy(), None);
    assert_eq!(ProcBind::Unpinned.policy(), None);
}

#[test]
fn places_resolve_to_positions_in_the_mask() {
    let t = xeon_llc_is_node();
    let cores = places(&t, Places::Cores);
    assert_eq!(cores.len(), 8);
    assert_eq!(cores.place(0), &[0, 4]);
    assert_eq!(cores.place(4), &[8, 12]);
    assert_eq!(places(&t, Places::Threads).len(), 16);
    for kind in [Places::NumaDomains, Places::LlCaches, Places::Sockets] {
        let l = places(&t, kind);
        assert_eq!(l.len(), 2);
        assert_eq!(l.place(1), r(8, 15).as_slice());
    }

    let snc = xeon_snc2();
    assert_eq!(places(&snc, Places::NumaDomains).len(), 4);
    assert_eq!(places(&snc, Places::LlCaches).len(), 4);
    assert_eq!(places(&snc, Places::Sockets).len(), 2);

    let epyc = epyc_nps1();
    let llc = places(&epyc, Places::LlCaches);
    assert_eq!(llc.len(), 4);
    assert_eq!(llc.place(1), ccx(1).as_slice());
    assert_eq!(places(&epyc, Places::NumaDomains).len(), 1);
    assert_eq!(places(&epyc, Places::Cores).place(31), &[31, 63]);
}

#[test]
fn places_are_positions_not_cpu_ids_in_a_partial_mask() {
    // The leader's mask is socket 1 of the LLC = node Xeon plus CPU 3.
    let t = xeon_llc_is_node();
    let mask: Vec<usize> = std::iter::once(3).chain(8..16).collect();
    let numa = Places::NumaDomains.resolve(&t, &mask).unwrap();
    assert_eq!(numa.len(), 2);
    assert_eq!(numa.place(0), &[0]);
    assert_eq!(numa.place(1), r(1, 8).as_slice());
    let cores = Places::Cores.resolve(&t, &mask).unwrap();
    assert_eq!(cores.place(0), &[0]);
    assert_eq!(cores.place(1), &[1, 5]); // CPUs 8 and 12
                                         // A CPU the topology does not classify is a place of its own.
    let numa = Places::NumaDomains.resolve(&t, &[0, 1, 99]).unwrap();
    assert_eq!(numa.len(), 2);
    assert_eq!(numa.place(1), &[2]);
}

#[test]
fn explicit_lists_are_checked_against_the_mask() {
    let t = xeon_llc_is_node();
    let mask = t.cpus();
    let list = Places::List(vec![vec![3, 2], vec![0]])
        .resolve(&t, mask)
        .unwrap();
    assert_eq!(list.place(0), &[2, 3]);
    assert_eq!(list.place(1), &[0]);
    let err = |l: Vec<Vec<usize>>| Places::List(l).resolve(&t, mask).unwrap_err();
    assert_eq!(err(vec![]), PlacesError::NoPlace);
    assert_eq!(err(vec![vec![0], vec![]]), PlacesError::EmptyPlace(1));
    assert_eq!(
        err(vec![vec![16]]),
        PlacesError::OutOfMask {
            position: 16,
            mask_len: 16
        }
    );
    assert_eq!(err(vec![vec![1], vec![2, 1]]), PlacesError::Overlap(1));
    assert_eq!(
        Places::Threads.resolve(&t, &[]).unwrap_err(),
        PlacesError::NoPlace
    );
}

#[test]
pub(crate) fn xeon_llc_is_node_spread_close_primary() {
    let t = xeon_llc_is_node();
    // P = 2 nodes.
    let nodes = places(&t, Places::NumaDomains);
    let s = at(&nodes, Policy::Spread, 0, 2);
    assert_eq!(on(&nodes, Policy::Spread, 2), vec![0, 1]);
    assert_eq!(subs(&s), vec![part(0, 1), part(1, 1)]);
    assert_eq!(subs(&at(&nodes, Policy::Spread, 0, 1)), vec![part(0, 2)]);
    assert_eq!(on(&nodes, Policy::Close, 2), vec![0, 1]);
    // T > P: blocks of 3 and 2 consecutive participants.
    assert_eq!(on(&nodes, Policy::Spread, 5), vec![0, 0, 0, 1, 1]);
    assert_eq!(on(&nodes, Policy::Close, 5), vec![0, 0, 0, 1, 1]);
    let s = at(&nodes, Policy::Spread, 0, 5);
    assert_eq!(subs(&s)[2], part(0, 1));
    assert_eq!(subs(&s)[3], part(1, 1));
    assert!(subs(&at(&nodes, Policy::Close, 0, 5))
        .iter()
        .all(|&p| p == part(0, 2)));
    assert_eq!(on(&nodes, Policy::Primary, 3), vec![0, 0, 0]);
    assert_eq!(
        at(&nodes, Policy::Primary, 1, 2),
        vec![
            Assignment {
                place: 1,
                partition: part(0, 2)
            };
            2
        ]
    );

    // P = 8 cores.
    let cores = places(&t, Places::Cores);
    let s = at(&cores, Policy::Spread, 0, 4);
    assert_eq!(on(&cores, Policy::Spread, 4), vec![0, 2, 4, 6]);
    assert_eq!(
        subs(&s),
        vec![part(0, 2), part(2, 2), part(4, 2), part(6, 2)]
    );
    // Uneven: 8 places in 3 subpartitions of 3, 3, 2.
    let s = at(&cores, Policy::Spread, 0, 3);
    assert_eq!(on(&cores, Policy::Spread, 3), vec![0, 3, 6]);
    assert_eq!(subs(&s), vec![part(0, 3), part(3, 3), part(6, 2)]);
    assert_eq!(on(&cores, Policy::Close, 3), vec![0, 1, 2]);
    // T > P = 8: the first T mod P = 4 places take two participants.
    let twelve = vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7];
    assert_eq!(on(&cores, Policy::Spread, 12), twelve);
    assert_eq!(on(&cores, Policy::Close, 12), twelve);
}

#[test]
fn parent_off_the_partition_start_wraps_inside_the_partition() {
    let cores = places(&xeon_llc_is_node(), Places::Cores);
    let close: Vec<usize> = at(&cores, Policy::Close, 6, 4)
        .iter()
        .map(|a| a.place)
        .collect();
    assert_eq!(close, vec![6, 7, 0, 1]);
    // Spread keeps participant 0 on the parent's place, in the subpartition
    // that holds it; the others start the following subpartitions.
    let s = at(&cores, Policy::Spread, 5, 4);
    assert_eq!(
        s.iter().map(|a| a.place).collect::<Vec<_>>(),
        vec![5, 6, 0, 2]
    );
    assert_eq!(
        subs(&s),
        vec![part(4, 2), part(6, 2), part(0, 2), part(2, 2)]
    );
    // T > P: the first block sits on the parent's place.
    let s = at(&cores, Policy::Close, 6, 10);
    assert_eq!(
        s.iter().map(|a| a.place).collect::<Vec<_>>(),
        vec![6, 6, 7, 7, 0, 1, 2, 3, 4, 5]
    );
    // A nested partition: places 4..8, parent on place 5.
    let mut out = [Assignment {
        place: 0,
        partition: part(0, 0),
    }; 3];
    assert!(assign_into(Policy::Close, part(4, 4), 5, &mut out));
    assert_eq!(out.map(|a| a.place), [5, 6, 7]);
    assert!(assign_into(Policy::Spread, part(4, 4), 4, &mut out[..2]));
    assert_eq!(
        out[1],
        Assignment {
            place: 6,
            partition: part(6, 2)
        }
    );
}

#[test]
fn xeon_snc2_spread_close_primary() {
    let t = xeon_snc2();
    let nodes = places(&t, Places::NumaDomains);
    // Spread over 4 nodes with T = 2 lands one participant per socket.
    assert_eq!(on(&nodes, Policy::Spread, 2), vec![0, 2]);
    assert_eq!(
        subs(&at(&nodes, Policy::Spread, 0, 2)),
        vec![part(0, 2), part(2, 2)]
    );
    assert_eq!(on(&nodes, Policy::Close, 2), vec![0, 1]);
    assert_eq!(on(&nodes, Policy::Spread, 4), vec![0, 1, 2, 3]);
    assert_eq!(on(&nodes, Policy::Close, 4), vec![0, 1, 2, 3]);
    // T > P.
    assert_eq!(on(&nodes, Policy::Spread, 6), vec![0, 0, 1, 1, 2, 3]);
    assert_eq!(on(&nodes, Policy::Close, 6), vec![0, 0, 1, 1, 2, 3]);
    assert_eq!(on(&nodes, Policy::Primary, 4), vec![0; 4]);
    // The L3 cut by node gives the same four places.
    assert_eq!(places(&t, Places::LlCaches), nodes);
    let sockets = places(&t, Places::Sockets);
    assert_eq!(on(&sockets, Policy::Spread, 3), vec![0, 0, 1]);
}

#[test]
pub(crate) fn epyc_nps1_spread_close_primary() {
    let t = epyc_nps1();
    let ccxs = places(&t, Places::LlCaches);
    assert_eq!(on(&ccxs, Policy::Spread, 2), vec![0, 2]);
    assert_eq!(
        subs(&at(&ccxs, Policy::Spread, 0, 2)),
        vec![part(0, 2), part(2, 2)]
    );
    assert_eq!(on(&ccxs, Policy::Close, 3), vec![0, 1, 2]);
    // T > P: two consecutive participants per CCX.
    assert_eq!(on(&ccxs, Policy::Spread, 8), vec![0, 0, 1, 1, 2, 2, 3, 3]);
    assert_eq!(on(&ccxs, Policy::Close, 8), vec![0, 0, 1, 1, 2, 2, 3, 3]);
    assert_eq!(on(&ccxs, Policy::Close, 7), vec![0, 0, 1, 1, 2, 2, 3]);
    assert_eq!(on(&ccxs, Policy::Primary, 5), vec![0; 5]);
    // One node: everything shares the single place.
    let node = places(&t, Places::NumaDomains);
    assert_eq!(on(&node, Policy::Spread, 4), vec![0; 4]);
    assert_eq!(on(&node, Policy::Close, 4), vec![0; 4]);
}

/// Maintainer point 1 on #88: "`T > P` follows OpenMP: consecutive
/// participants share a place." For every `P`, `T > P` and parent place, under
/// `close` and `spread`: each place takes `floor(T/P)` or `ceil(T/P)`
/// participants with consecutive numbers, the first block on the parent's
/// place and the next blocks on the following places.
#[test]
fn t_greater_than_p_consecutive_participants_share_a_place() {
    for p in 1..=9 {
        for t in p + 1..=40 {
            for parent in 0..p {
                for policy in [Policy::Close, Policy::Spread] {
                    let list = PlaceList {
                        places: (0..p).map(|i| Box::from([i])).collect(),
                    };
                    let a = at(&list, policy, parent, t);
                    let mut i = 0;
                    for k in 0..p {
                        let place = (parent + k) % p;
                        let run = a[i..].iter().take_while(|a| a.place == place).count();
                        assert!(
                            run == t / p || run == t.div_ceil(p),
                            "{policy:?} T={t} P={p} parent={parent}: block {k} of {run}"
                        );
                        if policy == Policy::Spread {
                            assert!(a[i..i + run].iter().all(|a| a.partition == part(place, 1)));
                        } else {
                            assert!(a[i..i + run].iter().all(|a| a.partition == part(0, p)));
                        }
                        i += run;
                    }
                    assert_eq!(i, t, "{policy:?} T={t} P={p}: every participant placed");
                }
            }
        }
    }
}

#[test]
fn t_at_most_p_gives_distinct_places() {
    for p in 1..=12 {
        for t in 1..=p {
            for parent in 0..p {
                for policy in [Policy::Close, Policy::Spread] {
                    let list = PlaceList {
                        places: (0..p).map(|i| Box::from([i])).collect(),
                    };
                    let a = at(&list, policy, parent, t);
                    assert_eq!(a[0].place, parent);
                    let mut seen = vec![false; p];
                    for x in &a {
                        assert!(!seen[x.place], "{policy:?} T={t} P={p} parent={parent}");
                        seen[x.place] = true;
                        assert!(x.partition.contains(x.place));
                    }
                    if policy == Policy::Spread {
                        // The subpartitions tile the partition.
                        let total: usize = a.iter().map(|x| x.partition.len).sum();
                        assert_eq!(total, p);
                        assert!(a
                            .iter()
                            .all(|x| x.partition.len == p / t || x.partition.len == p.div_ceil(t)));
                    }
                }
            }
        }
    }
}

#[test]
fn assign_rejects_out_of_range_inputs() {
    assert_eq!(assign(Policy::Close, part(0, 4), 0, 3, 3), None);
    assert_eq!(assign(Policy::Close, part(2, 4), 1, 3, 0), None);
    assert_eq!(assign(Policy::Spread, part(0, 0), 0, 1, 0), None);
    let mut out = [Assignment {
        place: 0,
        partition: part(0, 0),
    }; 2];
    assert!(!assign_into(Policy::Primary, part(0, 2), 2, &mut out));
    assert!(assign_into(Policy::Primary, part(0, 2), 1, &mut []));
}

#[test]
fn inherit_partition_cuts_a_partition_in_the_next_level() {
    let t = xeon_llc_is_node();
    let nodes = places(&t, Places::NumaDomains);
    let cores = places(&t, Places::Cores);
    let threads = places(&t, Places::Threads);
    // Node 1 (positions 8..16) as threads: places 8..16, led by its first.
    let one = std::iter::once(part(1, 1));
    assert_eq!(
        inherit_partition(&nodes, &threads, one, 1),
        Some((part(8, 8), 8))
    );
    // As cores: node 1's four cores (cores come in the order of their lowest
    // position).
    let one = std::iter::once(part(1, 1));
    assert_eq!(
        inherit_partition(&nodes, &cores, one, 1),
        Some((part(4, 4), 4))
    );
    // The hull of two partitions; the leader on the second.
    let two = [part(0, 1), part(1, 1)].into_iter();
    assert_eq!(
        inherit_partition(&nodes, &threads, two, 1),
        Some((part(0, 16), 8))
    );
    // Nothing to inherit.
    assert_eq!(
        inherit_partition(&nodes, &threads, std::iter::empty(), 0),
        None
    );
    assert_eq!(
        inherit_partition(&nodes, &threads, std::iter::once(part(1, 5)), 0),
        None
    );
}
