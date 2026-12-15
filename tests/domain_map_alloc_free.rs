//! Reading the place map of a region from a fresh token allocates nothing on
//! a warm path (threadteam-rs#88, maintainer point 2): the maintainer's case
//! is one new token per operation that reads `places()` on every call. The
//! first read of a token looks its placement up in the pool's cache, keyed by
//! the leader's mask, the clause and the width; only the first token with
//! given inputs resolves (and allocates) it.
//!
//! The counter is per thread, so it counts what the reading thread allocates
//! and nothing else. The first version counted process-wide and failed on
//! macOS (267 allocations after the loop against 258 before it, with the pool's
//! worker threads running in the background); the reads themselves run on one
//! thread and are what this test is about.
//!
//! Without the `ledger` feature, like `alloc_free.rs`: the ledger records every
//! token it mints, which allocates, and the counted window mints a token per
//! operation.
#![cfg(not(feature = "ledger"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use threadteam::{Exec, Pool, ProcBind};

struct Counting;

thread_local! {
    // `const` and without a destructor: reading or bumping it never allocates.
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn bump() {
    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
}

fn count() -> usize {
    ALLOCS.with(Cell::get)
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        bump();
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        bump();
        System.realloc(p, l, n)
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Everything a kernel reads from a token's map.
fn read(exec: &Exec<'_>) -> usize {
    let width = exec.budget().get();
    assert_eq!(exec.places().len(), width);
    assert!(!exec.domains().is_empty());
    let mut sink = exec.domains().len();
    for p in 0..=width {
        // `width` is the one out-of-range index.
        if let Some(pp) = exec.place(p) {
            sink += pp.domain_rank + pp.domain_width;
        }
        sink += exec.domain_index(p).unwrap_or(0);
    }
    sink + exec
        .places()
        .iter()
        .map(|p| p.domain_width)
        .max()
        .unwrap_or(0)
}

const CLAUSES: [Option<ProcBind>; 5] = [
    None,
    Some(ProcBind::Close),
    Some(ProcBind::Spread),
    Some(ProcBind::Primary),
    Some(ProcBind::Unpinned),
];

/// One operation of the maintainer's case: a new token per clause (and two
/// widths), each read in full, and a serial token.
fn operation(pool: &Pool) -> usize {
    let mut sink = 0;
    for width in [pool.width().get(), 1] {
        for clause in CLAUSES {
            let exec = Exec::new(pool, width).unwrap();
            let exec = match clause {
                Some(bind) => exec.proc_bind(bind),
                None => exec,
            };
            sink += read(&exec);
            // A token whose clause changes is looked up again.
            sink += read(&exec.proc_bind(ProcBind::Close));
        }
    }
    sink + read(&Exec::serial())
}

#[test]
fn reading_the_map_of_a_new_token_per_operation_allocates_nothing() {
    // The closing `team` scope acquires a cold member: the default 2 ms
    // acquisition timeout refuses it on a loaded or single-CPU host.
    let pool = Pool::builder()
        .threads(2)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let mut sink = 0usize;
    for _ in 0..20 {
        sink += operation(&pool); // warm-up: each placement is resolved once
    }
    let before = count();
    for _ in 0..500 {
        sink += operation(&pool);
    }
    let after = count();
    assert_eq!(
        after, before,
        "a new token's map read allocated (sink {sink})"
    );
    assert!(sink > 0);
    maps_say_what_is_pinned(&pool);
}

// Run after the counted window, in the same test: a second test would allocate
// on another thread of this binary while the first counts.
fn maps_say_what_is_pinned(pool: &Pool) {
    use threadteam::DomainKey;
    let width = pool.width().get();
    // Placed nowhere: one unknown domain of the whole width, never empty.
    let exec = Exec::new(pool, width)
        .unwrap()
        .proc_bind(ProcBind::Unpinned);
    assert_eq!(exec.domains(), &[DomainKey::UNKNOWN]);
    assert_eq!(exec.place(width - 1).unwrap().domain_rank, width - 1);
    assert_eq!(Exec::new(pool, 1).unwrap().domains(), &[DomainKey::UNKNOWN]);
    assert_eq!(Exec::serial().domains(), &[DomainKey::UNKNOWN]);
    // The token reports what a root scope it opens pins: the scope's map is
    // the token's.
    let mut exec = Exec::new(pool, width).unwrap();
    let token: Vec<_> = exec.places().to_vec();
    exec.team(|team| assert_eq!(team.places(), &token[..]))
        .unwrap();
}
