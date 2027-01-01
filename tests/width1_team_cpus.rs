//! A `Team` pins its participants when it is made and nothing afterwards, and a
//! team of one pins nobody (threadteam-rs#154, owner decision; it replaces the
//! per-entry pin of threadteam-rs#108). So under `PoolBuilder::cpus` a team of one
//! leaves its leader where it is and reports no place, while a one-slot token of a
//! team that was placed runs on, and reports, the leader's CPU of the set. A plain
//! token of one slot is still pinned to the set (`tests/width1_cpus.rs`).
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

/// Every inline entry of a one-slot token finds the mask `here`, on shared and on
/// exclusive tokens, and the thread has it between the entries.
fn check_entries(team: &mut threadteam::Team, here: &[usize]) {
    for exclusive in [false, true] {
        let mut mint = |f: &mut dyn FnMut(threadteam::Exec<'_>)| {
            if exclusive {
                f(team.exec_mut(1));
            } else {
                f(team.exec(1));
            }
            assert_eq!(own_cpus(), here, "between entries");
        };
        mint(&mut |e| e.fork(1, |_, _| assert_eq!(own_cpus(), here, "fork")));
        mint(&mut |e| e.for_ranges(4, grain(), |_| assert_eq!(own_cpus(), here, "for_ranges")));
        mint(&mut |e| {
            e.broadcast(|_| assert_eq!(own_cpus(), here, "broadcast"))
                .unwrap();
        });
        mint(&mut |e| e.external(|_| assert_eq!(own_cpus(), here, "external")));
        mint(&mut |mut e| {
            e.team(|t| t.run(|_, _| assert_eq!(own_cpus(), here, "team")))
                .unwrap();
        });
    }
}

/// The place a one-slot token of `team` reports, by the token and by its scope.
fn place_is_known(team: &threadteam::Team) -> bool {
    let mut e = team.exec(1);
    let place = e.place(0).unwrap();
    assert_eq!(e.domain_index(0), Some(0));
    e.team(|t| assert_eq!(t.place(0), Some(place), "the scope reports the same"))
        .unwrap();
    assert_eq!(place.node.is_unknown(), place.domain.is_unknown());
    !place.node.is_unknown()
}

#[test]
fn a_team_of_one_leaves_its_leader_where_it_is() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    for pool in [pool_on(&set), plain_pool()] {
        let mut team = pool.into_team(1).unwrap();
        assert_eq!(own_cpus(), wide, "making it moved nobody");
        check_entries(&mut team, &wide);
        assert!(!place_is_known(&team), "nobody was placed");
        drop(team);
        assert_eq!(own_cpus(), wide);
    }
}

/// Also when the leader moves afterwards, or is on one CPU already.
#[test]
fn a_team_of_one_follows_the_callers_own_mask() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let mut team = pool_on(&set).into_team(1).unwrap();
    for own in [vec![wide[0]], vec![set[1]], wide.clone()] {
        assert!(set_own_cpus(&own));
        check_entries(&mut team, &own);
    }
}

/// Next to a team that holds the thread on `S[0]`, a team of one on another set
/// does not move it, and releasing it does not release the other's pin.
#[test]
fn a_team_of_one_does_not_move_the_leader_of_another_team() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let team = pool_on(&set).into_team(2).unwrap();
    assert_eq!(own_cpus(), set[..1]);
    let mut one = pool_on(&set[..1]).into_team(1).unwrap();
    check_entries(&mut one, &set[..1]);
    drop(one);
    assert_eq!(
        own_cpus(),
        set[..1],
        "the other team still holds its leader"
    );
    drop(team);
    assert_eq!(own_cpus(), wide);
}

#[test]
fn a_one_slot_token_of_a_placed_team_is_on_the_leaders_cpu() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let mut team = pool_on(&set).into_team(2).unwrap();
    assert_eq!(own_cpus(), set[..1], "making the team placed it");
    check_entries(&mut team, &set[..1]);
    assert!(place_is_known(&team));
    // A wide exclusive token narrowed to one participant.
    team.exec_mut(2)
        .limit(NonZeroUsize::MIN)
        .fork(2, |_, _| assert_eq!(own_cpus(), set[..1], "limit"));
    drop(team);
    assert_eq!(own_cpus(), wide);
}

#[test]
fn a_panic_in_a_team_of_one_leaves_the_mask_alone() {
    let Some((wide, set)) = setup() else { return };
    let _restore = Restore(wide.clone());
    let team = pool_on(&set).into_team(1).unwrap();
    let r = catch_unwind(AssertUnwindSafe(|| {
        team.exec(1).fork(1, |_, _| panic!("boom"))
    }));
    assert!(r.is_err());
    assert_eq!(own_cpus(), wide);
}

/// The warm path of a team of one allocates nothing.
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
    fn a_warm_token_of_a_team_of_one_allocates_nothing() {
        let Some((wide, set)) = setup() else { return };
        let _restore = Restore(wide.clone());
        let team = pool_on(&set).into_team(1).unwrap();
        let run = || {
            let exec = team.exec(1);
            let sink = exec.place(0).unwrap().domain_width + exec.domains().len();
            exec.fork(1, |_, _| assert_eq!(own_cpus_len(), wide.len()));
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
