//! A single-participant token minted from a `Team` under `PoolBuilder::cpus` is
//! pinned to the set like a plain token (threadteam-rs#108): it resolves to a
//! CPU of the set, `place(0)` and `domain_index(0)` name that CPU's node and
//! domain, and the caller's mask is back on return and on unwind. Without
//! `cpus`, for a leader outside the set, and for a caller already on one CPU,
//! nothing changes.
#![cfg(all(feature = "parallel", target_os = "linux"))]

use std::num::NonZeroUsize;
use std::panic::{catch_unwind, AssertUnwindSafe};
use threadteam::{CoreId, Pool};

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

fn pool_on(cpus: &[usize]) -> Pool {
    let ids: Vec<CoreId> = cpus.iter().map(|&c| CoreId::new(c)).collect();
    Pool::builder()
        .cpus(&ids)
        .acquire_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap()
}

fn plain_pool() -> Pool {
    Pool::builder()
        .threads(2)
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

fn grain() -> NonZeroUsize {
    NonZeroUsize::MIN
}

/// Every inline entry of a width-1 token of `team` runs on `set[0]`, reports a
/// node and domain of the set, and gives `wide` back.
fn check_entries(team: &threadteam::Team, wide: &[usize], set: &[usize]) {
    let home = vec![set[0]];
    let exec = || team.exec(1);

    let e = exec();
    let place = e.place(0).unwrap();
    assert!(!place.node.is_unknown() && !place.domain.is_unknown());
    assert_eq!(e.domain_index(0), Some(0));
    drop(e);

    exec().fork(1, |_, _| assert_eq!(own_cpus(), home, "fork"));
    assert_eq!(own_cpus(), wide);
    exec().for_ranges(4, grain(), |_| assert_eq!(own_cpus(), home, "for_ranges"));
    assert_eq!(own_cpus(), wide);
    exec()
        .team(|t| {
            assert_eq!(own_cpus(), home, "team");
            let place = t.place(0).unwrap();
            assert!(!place.node.is_unknown() && !place.domain.is_unknown());
            assert_eq!(t.domain_index(0), Some(0));
        })
        .unwrap();
    assert_eq!(own_cpus(), wide);
}

/// [`check_entries`] on `exec_mut` tokens (#123): the inline pin of an explicit
/// set is placement, not leadership, so an exclusive token keeps it.
fn check_exclusive_entries(team: &mut threadteam::Team, wide: &[usize], set: &[usize]) {
    let home = vec![set[0]];

    let e = team.exec_mut(1);
    let place = e.place(0).unwrap();
    assert!(!place.node.is_unknown() && !place.domain.is_unknown());
    drop(e);

    team.exec_mut(1)
        .fork(1, |_, _| assert_eq!(own_cpus(), home, "fork"));
    assert_eq!(own_cpus(), wide);
    team.exec_mut(1)
        .for_ranges(4, grain(), |_| assert_eq!(own_cpus(), home, "for_ranges"));
    assert_eq!(own_cpus(), wide);
    team.exec_mut(1)
        .team(|_| assert_eq!(own_cpus(), home, "team"))
        .unwrap();
    assert_eq!(own_cpus(), wide);
    // A wide exclusive token narrowed to one participant.
    team.exec_mut(2)
        .limit(NonZeroUsize::MIN)
        .fork(2, |_, _| assert_eq!(own_cpus(), home, "limit"));
    assert_eq!(own_cpus(), wide);
}

#[test]
fn an_exclusive_width_one_token_is_pinned_to_the_set() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let mut team = pool_on(&set).into_team(1).unwrap();
    check_exclusive_entries(&mut team, &wide, &set);
    drop(team);
    // A team of two holds its leader on the set's first CPU, entries or not.
    let mut team = pool_on(&set).into_team(2).unwrap();
    assert_eq!(own_cpus(), set[..1]);
    check_exclusive_entries(&mut team, &set[..1], &set);
    drop(team);
    assert_eq!(own_cpus(), wide);
}

#[test]
fn a_team_of_one_token_is_pinned_to_the_set() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let team = pool_on(&set).into_team(1).unwrap();
    check_entries(&team, &wide, &set);
}

#[test]
fn a_width_one_token_of_a_placed_team_is_pinned_to_the_set() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let team = pool_on(&set).into_team(2).unwrap();
    // Making the team placed it: the leader is home between the entries too.
    assert_eq!(own_cpus(), set[..1]);
    check_entries(&team, &set[..1], &set);
    drop(team);
    assert_eq!(own_cpus(), wide);
}

#[test]
fn the_mask_is_restored_on_unwind() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let team = pool_on(&set).into_team(1).unwrap();
    let pinned = std::sync::atomic::AtomicBool::new(false);
    let r = catch_unwind(AssertUnwindSafe(|| {
        team.exec(1).fork(1, |_, _| {
            pinned.store(
                own_cpus() == vec![set[0]],
                std::sync::atomic::Ordering::Relaxed,
            );
            panic!("boom");
        })
    }));
    assert!(r.is_err());
    assert!(pinned.load(std::sync::atomic::Ordering::Relaxed));
    assert_eq!(own_cpus(), wide);
}

#[test]
fn a_leader_outside_the_set_keeps_today() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let team = pool_on(&set).into_team(1).unwrap();
    let outside = vec![wide[0]];
    assert!(set_own_cpus(&outside));
    let e = team.exec(1);
    assert!(e.place(0).unwrap().node.is_unknown());
    e.fork(1, |_, _| assert_eq!(own_cpus(), outside));
    assert_eq!(own_cpus(), outside);
}

#[test]
fn a_caller_already_on_one_cpu_keeps_today() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let team = pool_on(&set).into_team(1).unwrap();
    let one = vec![set[1]];
    assert!(set_own_cpus(&one));
    team.exec(1).fork(1, |_, _| assert_eq!(own_cpus(), one));
    assert_eq!(own_cpus(), one);
}

#[test]
fn without_cpus_a_team_token_of_one_is_not_pinned() {
    let Some((wide, _)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let team = plain_pool().into_team(1).unwrap();
    let e = team.exec(1);
    assert!(e.place(0).unwrap().node.is_unknown());
    e.fork(1, |_, _| assert_eq!(own_cpus(), wide));
    assert_eq!(own_cpus(), wide);
}

/// The guard keeps the old mask on the stack: the warm path allocates nothing.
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
    fn a_warm_pinned_team_token_of_one_allocates_nothing() {
        let Some((wide, set)) = setup() else { return };
        let _restore = Restore(wide);
        let team = pool_on(&set).into_team(1).unwrap();
        let run = || {
            let exec = team.exec(1);
            let sink = exec.place(0).unwrap().domain_width + exec.domains().len();
            exec.fork(1, |_, _| assert_eq!(own_cpus_len(), 1));
            sink
        };
        run();
        let before = ALLOCS.with(Cell::get);
        let mut sink = 0;
        for _ in 0..50 {
            sink += run();
        }
        assert_eq!(
            ALLOCS.with(Cell::get),
            before,
            "allocations on the warm path"
        );
        assert!(sink > 0);
    }

    /// Counts the mask without allocating.
    fn own_cpus_len() -> usize {
        // SAFETY: reads the calling thread's mask into a zeroed `cpu_set_t`.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set);
            libc::CPU_COUNT(&set) as usize
        }
    }
}
