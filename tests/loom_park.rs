//! Model check of the park/wake handshake of reserved members, of the staged
//! waits of a section, and of the latch a worker of another pool waits on after
//! submitting work.
//!
//! Run with `RUSTFLAGS="--cfg loom" cargo test --release --test loom_park`.
//! The model is the real `SlotParker` of a member and the real `Parker` of a
//! section (compiled against `loom` primitives): one leader and two members that
//! decided to park, one change of the state they wait on, and the wake-up. Loom explores the interleavings; a lost wake-up
//! shows up as a deadlock of the leader's join.
#![cfg(loom)]

use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use loom::sync::Arc;
use loom::thread;
use threadteam::{GrowModel, Parker, SlotParker};

const IDLE: usize = 1;
const RESERVED: usize = 3;

fn model(f: impl Fn() + Sync + Send + 'static) {
    let mut b = loom::model::Builder::new();
    b.preemption_bound = Some(3);
    b.check(f);
}

/// Two members that found no work, each on the parker of its own slot: they wait
/// while the generation is unchanged and the reservation holds.
fn members(
    gen: &Arc<AtomicUsize>,
    state: &Arc<AtomicUsize>,
    parkers: &[Arc<SlotParker>; 2],
) -> [thread::JoinHandle<()>; 2] {
    parkers.clone().map(|parker| {
        let (gen, state) = (gen.clone(), state.clone());
        thread::spawn(move || {
            parker.park_while(|| {
                gen.load(Ordering::SeqCst) == 0 && state.load(Ordering::SeqCst) == RESERVED
            });
        })
    })
}

#[test]
fn a_published_section_wakes_every_parking_member() {
    model(|| {
        let gen = Arc::new(AtomicUsize::new(0));
        let state = Arc::new(AtomicUsize::new(RESERVED));
        let parkers = [Arc::new(SlotParker::new()), Arc::new(SlotParker::new())];
        let ms = members(&gen, &state, &parkers);
        // Leader: publish, then wake.
        gen.fetch_add(1, Ordering::SeqCst);
        parkers.iter().for_each(|p| p.wake());
        for m in ms {
            m.join().unwrap();
        }
    });
}

#[test]
fn releasing_the_reservation_wakes_every_parking_member() {
    model(|| {
        let gen = Arc::new(AtomicUsize::new(0));
        let state = Arc::new(AtomicUsize::new(RESERVED));
        let parkers = [Arc::new(SlotParker::new()), Arc::new(SlotParker::new())];
        let ms = members(&gen, &state, &parkers);
        state.store(IDLE, Ordering::SeqCst);
        parkers.iter().for_each(|p| p.wake());
        for m in ms {
            m.join().unwrap();
        }
    });
}

/// The parker of a section: one wake reaches both threads that sleep on it.
#[test]
fn a_wake_reaches_every_thread_parked_on_a_shared_parker() {
    model(|| {
        let gen = Arc::new(AtomicUsize::new(0));
        let parker = Arc::new(Parker::new());
        let ms = [0, 1].map(|_| {
            let (gen, parker) = (gen.clone(), parker.clone());
            thread::spawn(move || parker.park_while(|| gen.load(Ordering::SeqCst) == 0))
        });
        gen.fetch_add(1, Ordering::SeqCst);
        parker.wake();
        for m in ms {
            m.join().unwrap();
        }
    });
}

/// Two rounds on one slot: also when the first wake leaves its token on the
/// member's thread, the second park ends with the second change and not before.
#[test]
fn a_member_that_parks_after_the_first_wake_is_woken_by_the_second() {
    model(|| {
        let gen = Arc::new(AtomicUsize::new(0));
        let parker = Arc::new(SlotParker::new());
        let m = {
            let (gen, parker) = (gen.clone(), parker.clone());
            thread::spawn(move || {
                for round in 1..=2 {
                    parker.park_while(|| gen.load(Ordering::SeqCst) < round);
                    assert!(gen.load(Ordering::SeqCst) >= round);
                }
            })
        };
        gen.fetch_add(1, Ordering::SeqCst);
        parker.wake();
        gen.fetch_add(1, Ordering::SeqCst);
        parker.wake();
        m.join().unwrap();
    });
}

/// Per-slot parkers: a leader wakes only the slot it published to; the member
/// of another slot stays asleep until its own state changes, and is then woken
/// by its own parker (no lost wake-up on either slot).
#[test]
fn a_wake_of_one_slot_leaves_the_other_asleep_until_its_own_change() {
    model(|| {
        let gens = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
        let state = Arc::new(AtomicUsize::new(RESERVED));
        let parkers = [Arc::new(SlotParker::new()), Arc::new(SlotParker::new())];
        let ms: Vec<_> = (0..2)
            .map(|i| {
                let (gen, state, parker) = (gens[i].clone(), state.clone(), parkers[i].clone());
                thread::spawn(move || {
                    parker.park_while(|| {
                        gen.load(Ordering::SeqCst) == 0 && state.load(Ordering::SeqCst) == RESERVED
                    });
                    // Woken by its own slot: the generation moved or the
                    // reservation ended.
                    assert!(
                        gen.load(Ordering::SeqCst) != 0 || state.load(Ordering::SeqCst) != RESERVED
                    );
                })
            })
            .collect();
        // Section addressed to slot 0 only.
        gens[0].fetch_add(1, Ordering::SeqCst);
        parkers[0].wake();
        // Release: every slot changed, every parker is woken.
        state.store(IDLE, Ordering::SeqCst);
        for p in &parkers {
            p.wake();
        }
        for m in ms {
            m.join().unwrap();
        }
    });
}

// ---------------------------------------------------------------------------
// The pre-wake of a team scope's opening (`Awake::pre_wake`, threadteam-rs#154),
// on the real `WakeGen`.

use threadteam::WakeGen;

/// One pre-wake, no section: each of two members that decided to park on its own
/// slot leaves its park, wherever the pre-wake falls in the handshake. Without
/// the wake in `WakeGen::advance`, or with the wake before the generation
/// changes, this deadlocks.
#[test]
fn a_pre_wake_ends_the_park_of_every_member() {
    model(|| {
        let slots: [Arc<(WakeGen, SlotParker)>; 2] =
            std::array::from_fn(|_| Arc::new((WakeGen::new(), SlotParker::new())));
        let ms = slots.clone().map(|slot| {
            // The episode began before the scope opened.
            let wake_seen = slot.0.current();
            thread::spawn(move || {
                slot.1.park_while(|| slot.0.current() == wake_seen);
                assert_eq!(slot.0.current(), 1);
            })
        });
        for slot in &slots {
            slot.0.advance(&slot.1);
        }
        for m in ms {
            m.join().unwrap();
        }
    });
}

/// A pre-wake, then the section it announces: the member runs the section exactly
/// once, whether the pre-wake finds it asleep, entering its park or before its
/// episode, and whether it is back asleep when the section comes. The member is
/// the loop of `member_loop` with an empty spin: an episode reads the pre-wake
/// generation, looks for a section, and parks.
#[test]
fn a_section_after_a_pre_wake_is_not_lost() {
    model(|| {
        let gen = Arc::new(AtomicUsize::new(0));
        let wake = Arc::new(WakeGen::new());
        let parker = Arc::new(SlotParker::new());
        let data = Arc::new(AtomicUsize::new(0));
        let m = {
            let (gen, wake, parker, data) =
                (gen.clone(), wake.clone(), parker.clone(), data.clone());
            thread::spawn(move || {
                let mut parks = 0;
                loop {
                    let wake_seen = wake.current();
                    if gen.load(Ordering::Acquire) != 0 {
                        break;
                    }
                    parks += 1;
                    parker.park_while(|| {
                        gen.load(Ordering::SeqCst) == 0 && wake.current() == wake_seen
                    });
                }
                // One pre-wake ends at most one park; the section ends the last.
                assert!(parks <= 2);
                assert_eq!(data.load(Ordering::Relaxed), 7);
            })
        };
        // `Awake::pre_wake`, then `Awake::publish_to`.
        wake.advance(&parker);
        data.store(7, Ordering::Relaxed);
        gen.fetch_add(1, Ordering::SeqCst);
        parker.wake();
        m.join().unwrap();
    });
}

/// A pre-wake races with the end of the reservation (the scope's token is dropped
/// right after the scope opened): the member leaves, whichever it sees first.
#[test]
fn a_release_after_a_pre_wake_is_not_lost() {
    model(|| {
        let state = Arc::new(AtomicUsize::new(RESERVED));
        let wake = Arc::new(WakeGen::new());
        let parker = Arc::new(SlotParker::new());
        let m = {
            let (state, wake, parker) = (state.clone(), wake.clone(), parker.clone());
            thread::spawn(move || {
                while state.load(Ordering::Acquire) == RESERVED {
                    let wake_seen = wake.current();
                    parker.park_while(|| {
                        state.load(Ordering::SeqCst) == RESERVED && wake.current() == wake_seen
                    });
                }
            })
        };
        wake.advance(&parker);
        state.store(IDLE, Ordering::SeqCst);
        parker.wake();
        m.join().unwrap();
    });
}

/// Repeated and concurrent pre-wakes of one slot: two from one thread and one from
/// another. None is lost, however they fall together.
#[test]
fn repeated_and_concurrent_pre_wakes_all_arrive() {
    model(|| {
        let slot = Arc::new((WakeGen::new(), SlotParker::new()));
        let m = {
            let slot = slot.clone();
            thread::spawn(move || loop {
                let wake_seen = slot.0.current();
                if wake_seen == 3 {
                    break;
                }
                slot.1.park_while(|| slot.0.current() == wake_seen);
            })
        };
        let other = {
            let slot = slot.clone();
            thread::spawn(move || slot.0.advance(&slot.1))
        };
        slot.0.advance(&slot.1);
        slot.0.advance(&slot.1);
        other.join().unwrap();
        m.join().unwrap();
    });
}

// ---------------------------------------------------------------------------
// The staged waits of a section (`docs/design/waiting.md`): the exact
// `Completion` and `Barrier` code, with a zero spin budget so every waiter goes
// straight to sleep on the shared parker.

use threadteam::{Barrier, Completion, Group, Waiter};

/// The leader sleeps in `join` until the last of two members finishes; the
/// member that brings the count to zero wakes it. A lost wake-up deadlocks.
#[test]
fn the_last_member_wakes_a_leader_asleep_in_join() {
    model(|| {
        let done = Arc::new(Completion::new(2));
        let sync = Arc::new(Parker::new());
        let ms: Vec<_> = (0..2)
            .map(|_| {
                let (done, sync) = (done.clone(), sync.clone());
                thread::spawn(move || unsafe {
                    Completion::finish(Arc::as_ptr(&done), Some(&sync))
                })
            })
            .collect();
        done.wait(Some(&sync), &mut Waiter::new(0));
        assert!(done.is_done());
        for m in ms {
            m.join().unwrap();
        }
    });
}

/// A two-level join: two members of one group finish through the group
/// counter, and the last one finishes the root in the group's name and wakes
/// the leader asleep in `join`. What both members wrote before finishing is
/// visible to the leader after it (a too weak group decrement shows up as a
/// stale read); a lost wake-up deadlocks.
#[test]
fn the_last_member_of_a_group_wakes_a_leader_asleep_in_join() {
    model(|| {
        let done = Arc::new(Completion::new(1));
        let group = Arc::new(Group::new());
        group.arm(2);
        let sync = Arc::new(Parker::new());
        let out = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);
        let ms: Vec<_> = (0..2)
            .map(|i| {
                let (done, group, sync, out) =
                    (done.clone(), group.clone(), sync.clone(), out.clone());
                thread::spawn(move || {
                    out[i].store(i + 1, Ordering::Relaxed);
                    unsafe { group.finish(Arc::as_ptr(&done), Some(&sync)) }
                })
            })
            .collect();
        done.wait(Some(&sync), &mut Waiter::new(0));
        assert_eq!(out[0].load(Ordering::Relaxed), 1);
        assert_eq!(out[1].load(Ordering::Relaxed), 2);
        for m in ms {
            m.join().unwrap();
        }
    });
}

/// Two participants pass two consecutive barrier rounds, sleeping on the
/// shared parker: the reset of `arrived` and the epoch bump of one round never
/// lose the other's arrival or wake-up in the next.
#[test]
fn consecutive_barrier_rounds_wake_every_sleeper() {
    model(|| {
        let barrier = Arc::new(Barrier::new(2));
        let cancelled = Arc::new(AtomicBool::new(false));
        let sync = Arc::new(Parker::new());
        let peer = {
            let (barrier, cancelled, sync) = (barrier.clone(), cancelled.clone(), sync.clone());
            thread::spawn(move || {
                for _ in 0..2 {
                    assert!(barrier.arrive(&cancelled, Some(&sync), &mut Waiter::new(0)));
                }
            })
        };
        for _ in 0..2 {
            assert!(barrier.arrive(&cancelled, Some(&sync), &mut Waiter::new(0)));
        }
        peer.join().unwrap();
    });
}

/// A participant asleep in a barrier that can never complete (the third
/// participant failed) is woken by the cancellation and leaves with `false`.
#[test]
fn a_cancellation_wakes_a_participant_asleep_in_a_barrier() {
    model(|| {
        let barrier = Arc::new(Barrier::new(3));
        let cancelled = Arc::new(AtomicBool::new(false));
        let sync = Arc::new(Parker::new());
        let waiter = {
            let (barrier, cancelled, sync) = (barrier.clone(), cancelled.clone(), sync.clone());
            thread::spawn(move || barrier.arrive(&cancelled, Some(&sync), &mut Waiter::new(0)))
        };
        // `Section::fail`: raise the flag (SeqCst), then wake.
        cancelled.store(true, Ordering::SeqCst);
        sync.wake();
        assert!(!waiter.join().unwrap());
    });
}

/// The grow phase of a reserved section (threadteam-rs#103), on the real
/// code: `GrowModel::section` is `WorkspaceReservation::run_with`'s per-
/// participant handshake (`Entry::grow` on the real entries, the failure
/// record, the early return, the per-entry check before the consumer's view),
/// closed by the real `Barrier`. One leader and one member sharing a domain;
/// the leader grows the panel. Each must see the whole phase: a barrier that
/// did not order the entry stores shows up as a short scratch or a null
/// panel; a lost wake-up deadlocks.
fn run_sections(
    model: &Arc<GrowModel>,
    barrier: &Arc<Barrier>,
    cancelled: &Arc<AtomicBool>,
    sync: &Arc<Parker>,
) -> (Option<(usize, usize)>, Option<(usize, usize)>) {
    let peer = {
        let (model, barrier, cancelled, sync) = (
            model.clone(),
            barrier.clone(),
            cancelled.clone(),
            sync.clone(),
        );
        thread::spawn(move || {
            model.section(1, || {
                barrier.arrive(&cancelled, Some(&sync), &mut Waiter::new(0))
            })
        })
    };
    let mine = model.section(0, || {
        barrier.arrive(cancelled, Some(sync), &mut Waiter::new(0))
    });
    (mine, peer.join().unwrap())
}

#[test]
fn the_grow_handshake_publishes_every_entry_before_consumer_code() {
    model(|| {
        let m = Arc::new(GrowModel::new(4096, 8192));
        let barrier = Arc::new(Barrier::new(2));
        let cancelled = Arc::new(AtomicBool::new(false));
        let sync = Arc::new(Parker::new());
        let (a, b) = run_sections(&m, &barrier, &cancelled, &sync);
        assert_eq!(a, Some((4096, 8192)));
        assert_eq!(b, Some((4096, 8192)));
        assert_eq!(m.failed(), 0);
    });
}

/// The OS refuses one entry: neither participant reaches the consumer, and
/// the refused size is recorded.
#[test]
fn a_failed_grow_in_the_real_handshake_is_seen_by_every_participant() {
    model(|| {
        let m = Arc::new(GrowModel::new(4096, 8192));
        m.refuse_next_alloc();
        let barrier = Arc::new(Barrier::new(2));
        let cancelled = Arc::new(AtomicBool::new(false));
        let sync = Arc::new(Parker::new());
        let (a, b) = run_sections(&m, &barrier, &cancelled, &sync);
        assert_eq!((a, b), (None, None));
        assert_ne!(m.failed(), 0);
    });
}

/// A participant cancelled out of the barrier (a peer panicked) returns before
/// the consumer's view, and the member asleep in the barrier is woken.
#[test]
fn a_cancelled_grow_barrier_skips_the_consumer_and_wakes_the_member() {
    model(|| {
        let m = Arc::new(GrowModel::new(4096, 8192));
        let barrier = Arc::new(Barrier::new(3));
        let cancelled = Arc::new(AtomicBool::new(false));
        let sync = Arc::new(Parker::new());
        let member = {
            let (m, barrier, cancelled, sync) =
                (m.clone(), barrier.clone(), cancelled.clone(), sync.clone());
            thread::spawn(move || {
                m.section(1, || {
                    barrier.arrive(&cancelled, Some(&sync), &mut Waiter::new(0))
                })
            })
        };
        cancelled.store(true, Ordering::SeqCst);
        sync.wake();
        assert_eq!(member.join().unwrap(), None);
    });
}

// The submission latch (`sched::submit_wait`): the exact `Latch` code. The
// waiter frees the shared state as soon as its wait returns, as the caller's
// frame does.

use loom::cell::UnsafeCell;
use threadteam::Latch;

struct Submission {
    out: UnsafeCell<usize>,
    latch: Latch,
}

/// The setter writes a result and sets the latch; the waiter, asleep or not
/// yet parked, wakes, reads that result, and frees the state. A lost wake-up
/// deadlocks (dropping the `unpark` from `Latch::set` fails this model).
///
/// The model does not check the flag's Release/Acquire pair: with both
/// accesses to the flag made relaxed, it still passes.
#[test]
fn a_set_latch_wakes_its_waiter() {
    model(|| {
        let submission = Box::into_raw(Box::new(Submission {
            out: UnsafeCell::new(0),
            latch: Latch::new(),
        }));
        let addr = submission as usize;
        let waiter = thread::current();
        let setter = thread::spawn(move || {
            let submission = addr as *const Submission;
            unsafe {
                (*submission).out.with_mut(|out| *out = 42);
                Latch::set(std::ptr::addr_of!((*submission).latch), waiter);
            }
        });
        unsafe {
            (*submission).latch.wait();
            assert_eq!((*submission).out.with(|out| *out), 42);
            drop(Box::from_raw(submission));
        }
        setter.join().unwrap();
    });
}

/// A member whose wake left a token on its thread, and that then waits on a latch
/// (it submits work to another pool): the token does not pass for the latch.
#[test]
fn a_token_left_by_a_slots_wake_does_not_open_a_latch() {
    model(|| {
        let slot = Arc::new((WakeGen::new(), SlotParker::new()));
        let waker = {
            let slot = slot.clone();
            thread::spawn(move || slot.0.advance(&slot.1))
        };
        slot.1.park_while(|| slot.0.current() == 0);
        let (latch, out) = (Arc::new(Latch::new()), Arc::new(AtomicUsize::new(0)));
        let setter = {
            let (latch, out, waiter) = (latch.clone(), out.clone(), thread::current());
            thread::spawn(move || {
                out.store(42, Ordering::Relaxed);
                unsafe { Latch::set(Arc::as_ptr(&latch), waiter) };
            })
        };
        latch.wait();
        assert_eq!(out.load(Ordering::Relaxed), 42);
        waker.join().unwrap();
        setter.join().unwrap();
    });
}
