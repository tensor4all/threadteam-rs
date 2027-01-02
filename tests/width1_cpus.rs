//! A region of one participant under `PoolBuilder::cpus` is pinned to the set
//! (spec 3.4, "including at width one", threadteam-rs#106): inline on its
//! caller, the caller runs on a CPU of the set, the region's participant place
//! names a node and domain of the set, and the caller's own mask is back when
//! the region ends, on return and on unwind. Without `cpus` nothing changes.
#![cfg(all(feature = "parallel", target_os = "linux"))]

use std::num::NonZeroUsize;
use std::panic::{catch_unwind, AssertUnwindSafe};
use threadteam::{CoreId, Exec, Pool};

fn own_cpus() -> Vec<usize> {
    // SAFETY: reads the calling thread's mask into a zeroed `cpu_set_t`.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        let r = libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set);
        assert_eq!(r, 0, "sched_getaffinity failed");
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| libc::CPU_ISSET(cpu, &set))
            .collect()
    }
}

fn set_own_cpus(cpus: &[usize]) -> bool {
    // SAFETY: builds a `cpu_set_t` and applies it to this thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in cpus {
            libc::CPU_SET(cpu, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

/// Puts the caller's mask back on drop.
struct Restore(Vec<usize>);

impl Drop for Restore {
    fn drop(&mut self) {
        set_own_cpus(&self.0);
    }
}

fn one() -> NonZeroUsize {
    NonZeroUsize::MIN
}

fn pool_on(cpus: &[usize]) -> Pool {
    let ids: Vec<CoreId> = cpus.iter().map(|&c| CoreId::new(c)).collect();
    Pool::builder()
        .cpus(&ids)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap()
}

/// The caller's mask, and a set of two of its CPUs strictly inside it
/// (`None`: the host gives the test fewer than three CPUs).
fn setup() -> Option<(Vec<usize>, Vec<usize>)> {
    let wide = own_cpus();
    (wide.len() >= 3).then(|| {
        let inner = wide[1..3].to_vec();
        (wide, inner)
    })
}

#[test]
fn every_inline_entry_runs_on_a_cpu_of_the_set_and_gives_the_mask_back() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let pool = pool_on(&set);
    let home = vec![set[0]];
    let exec = || Exec::new(&pool, 1).unwrap();

    exec().fork(1, |_, _| assert_eq!(own_cpus(), home, "fork"));
    assert_eq!(own_cpus(), wide);
    exec().for_ranges(4, NonZeroUsize::new(1).unwrap(), |_| {
        assert_eq!(own_cpus(), home, "for_ranges")
    });
    assert_eq!(own_cpus(), wide);
    exec()
        .broadcast(|_| assert_eq!(own_cpus(), home, "broadcast"))
        .unwrap();
    assert_eq!(own_cpus(), wide);
    exec().external(|w| {
        assert_eq!(w, one());
        assert_eq!(own_cpus(), home, "external");
    });
    assert_eq!(own_cpus(), wide);
    exec()
        .team(|team| {
            assert_eq!(own_cpus(), home, "team");
            let place = team.place(0).unwrap();
            assert!(!place.node.is_unknown() && !place.domain.is_unknown());
            assert_eq!(team.domain_index(0), Some(0));
        })
        .unwrap();
    assert_eq!(own_cpus(), wide);
}

/// A vendor call on a serial scope inside a one-slot region still runs, on the
/// region's CPU, in a debug build too: no `Team` is there whose token the caller
/// could use, so the debug assertion of `TeamExec::external` is not for it.
#[test]
fn a_serial_external_inside_an_inline_region_is_a_plain_call() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let pool = pool_on(&set);
    let exec = || Exec::new(&pool, 1).unwrap();
    let calls = std::sync::atomic::AtomicUsize::new(0);
    let vendor = || {
        let seen = Exec::serial().team(|mut team| {
            assert!(!team.widenable(), "the pin is the region's");
            team.external(own_cpus)
        });
        assert_eq!(seen.unwrap(), set[..1]);
        calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    };
    exec().fork(1, |_, _| vendor());
    exec().for_ranges(1, one(), |_| vendor());
    exec().broadcast(|_| vendor()).unwrap();
    exec().external(|_| vendor());
    exec().team(|_| vendor()).unwrap();
    assert_eq!(calls.into_inner(), 5, "every callback ran");
    // The scope of `Exec::team` owns the region's pin, so its `external` widens.
    exec()
        .team(|mut team| {
            assert!(team.widenable());
            assert_eq!(team.external(own_cpus), wide);
            assert_eq!(own_cpus(), set[..1], "pinned again after the call");
        })
        .unwrap();
    assert_eq!(own_cpus(), wide);
}

#[test]
fn the_place_names_a_node_and_domain_of_the_set() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide);
    let pool = pool_on(&set);
    let exec = Exec::new(&pool, 1).unwrap();
    let place = exec.place(0).unwrap();
    assert!(!place.node.is_unknown() && !place.domain.is_unknown());
    assert_eq!(exec.domain_index(0), Some(0));
    assert_eq!(exec.domains().len(), 1);
    // The pool's topology is cut to the set: one node holds its CPUs.
    let nodes: Vec<_> = pool.topology().nodes().collect();
    let held: Vec<usize> = nodes
        .iter()
        .flat_map(|(_, c)| c.iter().map(|c| c.get()))
        .collect();
    assert!(held.contains(&set[0]));
    assert!(held.iter().all(|c| set.contains(c)));
}

#[test]
fn the_mask_is_restored_on_unwind() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let pool = pool_on(&set);
    let pinned = std::sync::atomic::AtomicBool::new(false);
    let r = catch_unwind(AssertUnwindSafe(|| {
        Exec::new(&pool, 1).unwrap().fork(1, |_, _| {
            pinned.store(
                own_cpus() == vec![set[0]],
                std::sync::atomic::Ordering::Relaxed,
            );
            panic!("boom");
        })
    }));
    assert!(r.is_err());
    assert!(
        pinned.load(std::sync::atomic::Ordering::Relaxed),
        "the region ran on the set's CPU before it unwound"
    );
    assert_eq!(own_cpus(), wide);
}

#[test]
fn a_leader_outside_the_set_is_not_pinned() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let pool = pool_on(&set);
    let outside = vec![wide[0]];
    assert!(set_own_cpus(&outside));
    let exec = Exec::new(&pool, 1).unwrap();
    assert!(exec.place(0).unwrap().node.is_unknown());
    exec.fork(1, |_, _| assert_eq!(own_cpus(), outside));
    assert_eq!(own_cpus(), outside);
}

#[test]
fn without_cpus_a_region_of_one_is_not_pinned() {
    let Some((wide, _)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let pool = Pool::builder().threads(2).build().unwrap();
    let exec = Exec::new(&pool, 1).unwrap();
    assert!(exec.place(0).unwrap().node.is_unknown());
    exec.fork(1, |_, _| assert_eq!(own_cpus(), wide));
    assert_eq!(own_cpus(), wide);
}

/// The warm path allocates nothing with `cpus` set, as without it (#88 gates
/// cover the unset case): the guard keeps the old mask on the stack.
#[cfg(not(feature = "ledger"))]
mod alloc_free {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct Counting;

    thread_local! {
        static ALLOCS: Cell<usize> = const { Cell::new(0) };
    }

    fn bump() {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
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
    fn a_warm_pinned_region_of_one_allocates_nothing() {
        let Some((wide, set)) = setup() else { return };
        let _restore = Restore(wide);
        let pool = pool_on(&set);
        let run = |pool: &Pool| {
            let exec = Exec::new(pool, 1).unwrap();
            let sink = exec.place(0).unwrap().domain_width + exec.domains().len();
            exec.fork(1, |_, _| {
                // Not `own_cpus`: reading the mask must not allocate.
                // SAFETY: reads this thread's mask into a zeroed `cpu_set_t`.
                let pinned = unsafe {
                    let mut m: libc::cpu_set_t = std::mem::zeroed();
                    libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut m);
                    libc::CPU_COUNT(&m) == 1 && libc::CPU_ISSET(set[0], &m)
                };
                assert!(pinned, "the warm region runs on the set's CPU");
            });
            sink
        };
        run(&pool);
        let before = ALLOCS.with(Cell::get);
        let mut sink = 0;
        for _ in 0..50 {
            sink += run(&pool);
        }
        assert_eq!(
            ALLOCS.with(Cell::get),
            before,
            "allocations on the warm path"
        );
        assert!(sink > 0);
    }
}
