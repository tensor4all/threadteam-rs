//! threadteam-rs#88 phase 3a: the per-level placement settings are stored and
//! read back; placement does not read them yet.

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
