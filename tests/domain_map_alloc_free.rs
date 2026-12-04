//! Reading the place map of a region from its token allocates nothing
//! (threadteam-rs#88, maintainer point 2): `participant`, `domain_index` and
//! `domains` are reads of a map built once by `Exec::placed`.
//!
//! The counter is per thread, so it counts what the reading thread allocates
//! and nothing else. The first version counted process-wide and failed on
//! macOS (267 allocations after the loop against 258 before it, with the pool's
//! worker threads running in the background); the reads themselves run on one
//! thread and are what this test is about.
#![cfg(feature = "parallel")]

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

#[test]
fn reading_the_map_from_a_token_allocates_nothing() {
    let pool = Pool::builder().threads(3).build().unwrap();
    for bind in [ProcBind::Close, ProcBind::Spread] {
        let exec = Exec::new(&pool, 3).unwrap().proc_bind(bind).placed();
        let width = exec.budget().get();
        assert!(
            exec.participant(0).is_some(),
            "the places of this machine did not resolve"
        );
        let mut sink = 0usize;
        let before = count();
        for n in 0..2000 {
            let p = n % (width + 1); // includes one out-of-range index
            if let Some(pp) = exec.participant(p) {
                sink += pp.domain_rank + pp.domain_width;
            }
            sink += exec.domain_index(p).unwrap_or(0);
            sink += exec.domains().len();
        }
        let after = count();
        assert_eq!(after, before, "a read allocated ({bind:?}, sink {sink})");
        assert!(sink > 0);
    }
    a_token_without_a_map_reads_as_empty(&pool);
}

// Run after the counted window, in the same test: a second test would allocate
// on another thread of this binary while the first counts.
fn a_token_without_a_map_reads_as_empty(pool: &Pool) {
    let exec = Exec::new(pool, 2).unwrap();
    assert!(exec.participant(0).is_none());
    assert!(exec.domains().is_empty());
    let exec = exec
        .proc_bind(ProcBind::Close)
        .placed()
        .proc_bind(ProcBind::Spread);
    assert!(
        exec.domain_map().is_none(),
        "a changed clause drops the map"
    );
}
