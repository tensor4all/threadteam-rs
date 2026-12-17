//! A warm reserved section of a team's workspace allocates nothing, and the
//! cold one grows once (threadteam-rs#103, spec §9).
#![cfg(all(feature = "parallel", not(feature = "ledger")))]

use core::alloc::Layout;
use std::alloc::{GlobalAlloc, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use threadteam::{Pool, WorkspaceReq};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
        System.realloc(p, l, n)
    }
}

#[global_allocator]
static A: Counting = Counting;

fn allocs_in(f: impl FnOnce()) -> usize {
    let before = ALLOCS.load(Ordering::SeqCst);
    f();
    ALLOCS.load(Ordering::SeqCst) - before
}

// One test: the counter is process-global.
#[test]
fn a_warm_reserved_section_allocates_nothing() {
    let pool = Pool::builder()
        .threads(4)
        .idle_spin(Duration::from_secs(5))
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    // Workers' first sleep allocates inside Rayon (see team_alloc_free.rs).
    std::thread::sleep(Duration::from_millis(300));
    let mut team = pool.into_team(4).unwrap();
    let req = WorkspaceReq {
        per_member: Layout::from_size_align(1 << 20, 64).unwrap(),
        per_domain: Some(Layout::from_size_align(1 << 16, 64).unwrap()),
    };
    let sink = AtomicUsize::new(0);
    let call = |team: &threadteam::Team| {
        team.exec(4)
            .team(|mut t| {
                let mut res = t.reserve(&req).unwrap();
                res.ensure().unwrap();
                res.run_with(|p, ws| {
                    ws.member_scratch()[0].write(p.index() as u8);
                    sink.fetch_add(ws.domain_panel().len(), Ordering::Relaxed);
                })
                .unwrap();
            })
            .unwrap();
    };
    let size = team.size().get();
    // Cold: the entries grow (the pages come from the OS, not the allocator),
    // and the metadata of the first reservation is allocated once.
    call(&team);
    let entries = team.workspace_stats().entries;
    assert!(entries >= size, "a slot per participant, then the panels");
    for _ in 0..20 {
        call(&team); // warm-up of the sections themselves
    }
    for round in 0..20 {
        assert_eq!(allocs_in(|| call(&team)), 0, "round {round}");
    }
    assert_eq!(
        team.workspace_stats().entries,
        entries,
        "no growth when warm"
    );
    assert!(sink.load(Ordering::Relaxed) > 0);
    team.clear_workspace();
    assert_eq!(team.workspace_stats().entries, 0);
}
