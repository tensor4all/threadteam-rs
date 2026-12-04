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
