//! Dispatch inside a reservation allocates nothing (without the ledger).
#![cfg(all(feature = "parallel", not(feature = "ledger")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use threadteam::{Exec, Pool};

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

/// A hang is a failure: abort the whole process if the test body stalls.
fn watchdog() -> impl Drop {
    struct Stop(std::sync::mpsc::Sender<()>);
    impl Drop for Stop {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        // Warm the channel's thread-local state and announce readiness before
        // the test starts counting allocations: this thread must not allocate
        // inside a measured window.
        let _ = rx.recv_timeout(Duration::from_millis(1));
        let _ = ready_tx.send(());
        if rx.recv_timeout(Duration::from_secs(45)).is_err() {
            eprintln!("watchdog: test stalled");
            std::process::exit(101);
        }
    });
    ready_rx.recv().unwrap();
    Stop(tx)
}

fn allocs_in(f: impl FnOnce()) -> usize {
    let before = ALLOCS.load(Ordering::SeqCst);
    f();
    ALLOCS.load(Ordering::SeqCst) - before
}

/// Parks every worker of `pool` once, before the windows below are counted.
///
/// A Rayon worker's `Sleep` keeps its `pthread_mutex_t` in a `OnceBox`, so the
/// first `lock()` inside `Sleep::sleep` allocates it. That is upstream of this
/// crate and happens once per worker, but it lands in whichever measured window
/// contains a worker's first sleep, which made this test fail at random rounds.
/// Idling each pool before it is used takes that first sleep outside the
/// windows.
fn park_workers(_pool: &Pool) {
    std::thread::sleep(Duration::from_millis(300));
}

// One test: the counter is process-global.
#[test]
fn team_dispatch_does_not_allocate_after_warm_up() {
    let _w = watchdog();
    let pool = Pool::builder()
        .threads(4)
        .idle_spin(Duration::from_secs(5))
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    park_workers(&pool);
    let mut exec = Exec::new(&pool, 4).unwrap();
    let sink = AtomicUsize::new(0);
    exec.team(|mut team| {
        let phases = |team: &mut threadteam::TeamExec<'_>| {
            team.reborrow().run(|i, _| {
                sink.fetch_add(i, Ordering::Relaxed);
            });
            team.reborrow().run_with(|p| {
                p.barrier().unwrap();
                sink.fetch_add(p.index(), Ordering::Relaxed);
            });
            // The scope's map, and its children's (threadteam-rs#88).
            sink.fetch_add(
                team.places().len() + team.domains().len(),
                Ordering::Relaxed,
            );
            team.reborrow()
                .split(&[2, 2], |c, child| {
                    sink.fetch_add(child.domain_index(1).unwrap_or(0), Ordering::Relaxed);
                    child.run(|i, _| {
                        sink.fetch_add(i + c, Ordering::Relaxed);
                    });
                })
                .unwrap();
            team.reborrow().fork(3, |_, child| child.run(|_, _| {}));
        };
        for _ in 0..50 {
            phases(&mut team); // warm-up
        }
        for round in 0..20 {
            assert_eq!(allocs_in(|| phases(&mut team)), 0, "round {round}");
        }
    })
    .unwrap();
    assert!(sink.load(Ordering::Relaxed) > 0);

    // Team-minted tokens: fork / for_ranges / broadcast / team, warm and
    // right after members parked (unpark must not allocate either).
    let pool = Pool::builder()
        .threads(4)
        .idle_spin(Duration::from_millis(1))
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    park_workers(&pool);
    let team = pool.into_team(4).unwrap();
    let mut exec = team.exec(4);
    let grain = std::num::NonZeroUsize::MIN;
    let phases = |exec: &mut Exec<'_>| {
        exec.reborrow().fork(7, |i, child| {
            sink.fetch_add(i + child.places().len(), Ordering::Relaxed);
            child.fork(2, |_, c| {
                sink.fetch_add(c.domains().len(), Ordering::Relaxed);
            });
        });
        exec.reborrow().for_ranges(100, grain, |r| {
            sink.fetch_add(r.len(), Ordering::Relaxed);
        });
        exec.reborrow()
            .broadcast(|i| {
                sink.fetch_add(i, Ordering::Relaxed);
            })
            .unwrap();
        exec.reborrow().team(|t| t.run(|_, _| {})).unwrap();
    };
    for _ in 0..50 {
        phases(&mut exec);
    }
    for round in 0..20 {
        assert_eq!(allocs_in(|| phases(&mut exec)), 0, "warm round {round}");
    }
    for round in 0..5 {
        std::thread::sleep(Duration::from_millis(30)); // members park
        assert_eq!(
            allocs_in(|| phases(&mut exec)),
            0,
            "after park, round {round}"
        );
    }
    // One thread leads one `Team` at a time.
    drop(exec);
    drop(team);

    // A team wide enough for the two-level shape: the x86_64-avx512 row prices
    // 12-wide sections in 3 groups, and the members stay hot between the
    // sections, so the group heads publish and the groups combine. The group
    // counters live in the pool; nothing is allocated per section.
    let pool = Pool::builder()
        .threads(12)
        .dispatch_costs(threadteam::DispatchCosts::for_class(
            threadteam::HostClass::X86_64Avx512,
        ))
        .idle_spin(Duration::from_secs(5))
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    park_workers(&pool);
    if pool.width().get() == 12 {
        let team = pool.into_team(12).unwrap();
        let mut exec = team.exec(12);
        let mut slots = [0usize; 12];
        let mut wide = |exec: &mut Exec<'_>| {
            exec.reborrow()
                .fork_sized_slots(&[1; 12], &mut slots, |i, s, _| *s += i)
                .unwrap();
            exec.reborrow()
                .for_ranges(12, std::num::NonZeroUsize::MIN, |r| {
                    sink.fetch_add(r.len(), Ordering::Relaxed);
                });
        };
        for _ in 0..50 {
            wide(&mut exec);
        }
        for round in 0..20 {
            assert_eq!(allocs_in(|| wide(&mut exec)), 0, "two-level round {round}");
        }
    }

    // Participant pinning on: making the team placed the participants, once.
    // Minting a root token of it, running a root team scope through the token
    // (which checks the leader's mask) and dropping the token must not
    // allocate: the check uses a `cpu_set_t` value, never a `Vec`.
    let pool = Pool::builder()
        .threads(4)
        .proc_bind(&[threadteam::ProcBind::Auto])
        .idle_spin(Duration::from_millis(1))
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    park_workers(&pool);
    let team = pool.into_team(4).unwrap();
    let token_phases = |team: &threadteam::Team| {
        let mut exec = team.exec(4); // mint
        exec.team(|mut team| {
            team.reborrow().run(|_, _| {});
            team.reborrow().run_with(|p| {
                let _ = p.barrier();
            });
        })
        .expect("the team token opens its scope");
        // pinned members dispatch as usual
        exec.reborrow().fork(2, |_, mut child| {
            assert!(!child.domains().is_empty());
            child
                .team(|team| team.run(|_, _| {}))
                .expect("carried sub-team");
        });
        drop(exec); // drop
                    // A narrower token of the same team, minted and read on every call:
                    // it reports the first participants of the team's placement, found
                    // in the team's resolved placement, and opens a narrower scope.
        let mut narrow = team.exec(2);
        assert_eq!(narrow.places().len(), 2);
        narrow
            .team(|t| {
                assert_eq!(t.places().len(), 2);
                t.run(|_, _| {});
            })
            .expect("the narrower token opens its scope");
        drop(narrow);
    };
    for _ in 0..50 {
        token_phases(&team); // warm-up
    }
    for round in 0..20 {
        assert_eq!(allocs_in(|| token_phases(&team)), 0, "pinned round {round}");
    }
    drop(team);

    // A zero spin budget: every join and barrier wait that does not finish at
    // once goes to sleep on the pool's parker (`docs/design/waiting.md`), and
    // every member waits for work asleep. Neither the sleep nor the wake-up
    // allocates. The shares are uneven, so that waiters do sleep.
    let pool = Pool::builder()
        .threads(4)
        .spin_polls(0)
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap();
    park_workers(&pool);
    let team = pool.into_team(4).unwrap();
    let mut exec = team.exec(4);
    let sleeping_phases = |exec: &mut Exec<'_>| {
        exec.reborrow()
            .team(|mut t| {
                t.reborrow().run(|i, _| {
                    if i == 1 {
                        std::thread::sleep(Duration::from_micros(200));
                    }
                });
                t.reborrow().run_with(|p| {
                    if p.index() == 2 {
                        std::thread::sleep(Duration::from_micros(200));
                    }
                    p.barrier().unwrap();
                    sink.fetch_add(p.index(), Ordering::Relaxed);
                });
            })
            .unwrap();
    };
    for _ in 0..50 {
        sleeping_phases(&mut exec);
    }
    for round in 0..20 {
        assert_eq!(
            allocs_in(|| sleeping_phases(&mut exec)),
            0,
            "sleeping round {round}"
        );
    }
    drop(exec);
    drop(team);

    // An exclusive token (#123), minted per call: the inline loop, a phase
    // that fans out, and a team handoff, mint and drop included, allocate
    // nothing once warm.
    let mut team = Pool::builder()
        .threads(4)
        .idle_spin(Duration::from_millis(1))
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap()
        .into_team(4)
        .unwrap();
    let grain = std::num::NonZeroUsize::MIN;
    let exclusive = |team: &mut threadteam::Team| {
        for _ in 0..4 {
            let mut exec = team.exec_mut(4);
            if !exec.may_pay(Duration::from_nanos(1), 1) {
                exec.reborrow().fork(1, |i, _| {
                    sink.fetch_add(i, Ordering::Relaxed);
                });
            }
        }
        let mut exec = team.exec_mut(4);
        exec.reborrow().fork(4, |i, child| {
            child.fork(2, |_, _| {
                sink.fetch_add(i, Ordering::Relaxed);
            });
        });
        exec.reborrow().for_ranges(100, grain, |r| {
            sink.fetch_add(r.len(), Ordering::Relaxed);
        });
        exec.team(|t| t.run(|_, _| {})).unwrap();
    };
    for _ in 0..50 {
        exclusive(&mut team);
    }
    for round in 0..20 {
        assert_eq!(
            allocs_in(|| exclusive(&mut team)),
            0,
            "exclusive round {round}"
        );
    }
}
