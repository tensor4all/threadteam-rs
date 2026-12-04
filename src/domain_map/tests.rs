use super::*;
use crate::places::tests::{epyc_nps1, xeon_llc_is_node};
use crate::places::{Partition, Places};

/// The domain key `assign` implies for participant `i`, derived without
/// `DomainMap`: the cache domain holding the lowest CPU of its place.
fn expected_domain(t: &Topology, list: &PlaceList, mask: &[usize], place: usize) -> DomainKey {
    let cpu = mask[list.place(place)[0]];
    let i = t
        .cache_domains()
        .iter()
        .position(|d| d.cpus().contains(&cpu))
        .unwrap();
    DomainKey(i as u32)
}

#[test]
fn map_agrees_with_assign_for_p_places_and_t_threads() {
    for t in [xeon_llc_is_node(), epyc_nps1()] {
        let mask = t.cpus().to_vec();
        for kind in [Places::Cores, Places::LlCaches, Places::NumaDomains] {
            let list = kind.resolve(&t, &mask).unwrap();
            let p = list.len();
            for policy in [Policy::Close, Policy::Spread] {
                for width in 1..=2 * p + 3 {
                    let part: Partition = list.full();
                    let map = DomainMap::build(&t, &mask, &list, policy, 0, width).unwrap();
                    assert_eq!(map.width(), width);
                    assert!(map.participant(width).is_none());
                    assert!(map.domain_index(width).is_none());
                    let doms: Vec<DomainKey> = (0..width)
                        .map(|i| {
                            let a = assign(policy, part, 0, width, i).unwrap();
                            expected_domain(&t, &list, &mask, a.place)
                        })
                        .collect();
                    let mut distinct = doms.clone();
                    distinct.sort_by_key(|d| d.0);
                    distinct.dedup();
                    assert_eq!(map.domains(), &distinct[..]);
                    for i in 0..width {
                        let pp = map.participant(i).unwrap();
                        assert_eq!(pp.domain, doms[i]);
                        assert!(!pp.node.is_unknown());
                        assert_eq!(map.domains()[map.domain_index(i).unwrap()], doms[i]);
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
    let mask = t.cpus().to_vec();
    let list = Places::LlCaches.resolve(&t, &mask).unwrap();
    let m = DomainMap::build(&t, &mask, &list, Policy::Close, 0, 8).unwrap();
    assert_eq!(m.domains().len(), 4);
    assert_eq!(m.participant(5).unwrap().domain_rank, 1);
    assert_eq!(m.participant(5).unwrap().domain_width, 2);
    let u = DomainMap::unknown(3);
    assert_eq!(u.domains(), &[DomainKey::UNKNOWN]);
    assert_eq!(u.participant(2).unwrap().domain_rank, 2);
    assert!(u.participant(0).unwrap().node.is_unknown());
}
