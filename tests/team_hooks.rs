//! Forced interleavings of the park/wake handshake (feature `test-hooks`).
//!
//! A hook pauses the member (or the leader) at a chosen point of the handshake,
//! the test dispatches a section meanwhile, then lets the paused thread go. The
//! real protocol must complete the section; a deliberately broken protocol
//! (`Mutation`) must stall in exactly this interleaving, which shows the test
//! can see the bug. Each scenario takes well under a second.
#![cfg(all(feature = "test-hooks", feature = "parallel"))]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use threadteam::test_hooks::{self, Mutation, Point};
use threadteam::{Pool, Team};

/// The hooks are process-global: one scenario at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// A hang is a failure: abort the whole process if the test body stalls.
fn watchdog() -> impl Drop {
    struct Stop(Sender<()>);
    impl Drop for Stop {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let (tx, rx) = channel::<()>();
    std::thread::spawn(move || {
        if rx.recv_timeout(Duration::from_secs(45)).is_err() {
            eprintln!("watchdog: test stalled");
            std::process::exit(101);
        }
    });
    Stop(tx)
}

/// Pauses the first thread that hits it once armed, until released.
///
/// The pause sleeps and polls. It must not wait in a channel: that parks the
/// thread, and would consume the token of a wake that comes during the pause,
/// which is the very thing the scenarios look at.
struct Pauser {
    armed: AtomicBool,
    reached: Mutex<Sender<()>>,
    go: AtomicBool,
}

struct Handle {
    pauser: Arc<Pauser>,
    reached: Receiver<()>,
}

impl Handle {
    fn new() -> Handle {
        let (reached_tx, reached) = channel();
        Handle {
            pauser: Arc::new(Pauser {
                armed: AtomicBool::new(false),
                reached: Mutex::new(reached_tx),
                go: AtomicBool::new(false),
            }),
            reached,
        }
    }

    fn arm(&self) {
        self.pauser.armed.store(true, Ordering::SeqCst);
    }

    fn wait_reached(&self) {
        self.reached
            .recv_timeout(Duration::from_secs(5))
            .expect("the paused thread reached its hook point");
    }

    fn release(&self) {
        self.pauser.release();
    }
}

impl Pauser {
    fn release(&self) {
        self.go.store(true, Ordering::SeqCst);
    }

    fn hit(&self) {
        if self.armed.swap(false, Ordering::SeqCst) {
            let _ = self.reached.lock().unwrap().send(());
            while !self.go.swap(false, Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

/// Waits until the member has reached its first wait so that arming a pause cannot
/// catch the member before the scenario starts.
static PARKS: AtomicUsize = AtomicUsize::new(0);

fn wait_first_park() {
    let start = std::time::Instant::now();
    while PARKS.load(Ordering::SeqCst) == 0 {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "the member never parked"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    // Let it enter the wait itself.
    std::thread::sleep(Duration::from_millis(20));
}

/// Clears hook and mutation when a scenario ends, also on panic.
struct Reset;

impl Drop for Reset {
    fn drop(&mut self) {
        test_hooks::set_hook(None);
        test_hooks::set_mutation(Mutation::None);
    }
}

/// Two members' worth of pool is not needed: one member, parked at once
/// (`idle_spin` zero), is the whole scene.
fn team() -> Team {
    Pool::builder()
        .threads(2)
        .idle_spin(Duration::ZERO)
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap()
        .into_team(2)
        .expect("an idle pool")
}

fn run_section(team: &Team, hits: &AtomicUsize) {
    run_on(team.exec(2), hits);
}

fn run_on(exec: threadteam::Exec<'_>, hits: &AtomicUsize) {
    exec.fork(2, |_, _| {
        hits.fetch_add(1, Ordering::SeqCst);
    });
}

/// Pauses the next thread that reaches `point`, once the handle is armed.
fn install(points: [(Point, &Handle); 2]) {
    let points = points.map(|(point, handle)| (point, handle.pauser.clone()));
    test_hooks::set_hook(Some(Arc::new(move |point| {
        if point == Point::ParkChecked {
            PARKS.fetch_add(1, Ordering::SeqCst);
        }
        for (at, pauser) in &points {
            if *at == point {
                pauser.hit();
            }
        }
    })));
}

/// The member is paused at `point` just before it would sleep; a section is
/// dispatched by another thread; the member is released after a pause. Reports
/// whether the section finished (a stalled protocol is recovered with a correct
/// wake-up so that the scenario can end).
fn member_paused_then_dispatch(point: Point, mutation: Mutation) -> bool {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _reset = Reset;
    PARKS.store(0, Ordering::SeqCst);
    let (paused, unused) = (Handle::new(), Handle::new());
    install([(point, &paused), (Point::WakeBegin, &unused)]);
    let team = team();
    wait_first_park();
    paused.arm();
    let hits = AtomicUsize::new(0);
    // Section A wakes the member; afterwards it parks again and meets the pause.
    run_section(&team, &hits);
    paused.wait_reached();
    test_hooks::set_mutation(mutation);

    let (done_tx, done_rx) = channel();
    // The `Team` stays here; its token dispatches from the other thread.
    let (exec, hits_ref) = (team.exec(2), &hits);
    let finished = std::thread::scope(|s| {
        s.spawn(move || {
            run_on(exec, hits_ref); // section B
            let _ = done_tx.send(());
        });
        // B has published while the member is paused.
        std::thread::sleep(Duration::from_millis(50));
        paused.release();
        let finished = done_rx.recv_timeout(Duration::from_millis(600)).is_ok();
        if !finished {
            test_hooks::set_mutation(Mutation::None);
            test_hooks::wake_parked(team.pool());
        }
        finished
    });
    if finished {
        assert_eq!(hits.load(Ordering::SeqCst), 4, "both sections ran fully");
    }
    finished
}

#[test]
fn a_section_published_while_the_member_is_about_to_park_is_not_missed() {
    let _w = watchdog();
    assert!(member_paused_then_dispatch(
        Point::ParkRaised,
        Mutation::None
    ));
}

/// The leader finds nobody parked, and wakes nobody: the member's re-check is what
/// sees the section.
#[test]
fn a_section_published_before_the_member_announces_its_park_is_not_missed() {
    let _w = watchdog();
    assert!(member_paused_then_dispatch(
        Point::ParkBegin,
        Mutation::None
    ));
}

#[test]
fn a_section_published_between_the_members_check_and_its_wait_is_not_missed() {
    let _w = watchdog();
    assert!(member_paused_then_dispatch(
        Point::ParkChecked,
        Mutation::None
    ));
}

#[test]
fn the_first_interleaving_stalls_when_the_member_skips_its_recheck() {
    let _w = watchdog();
    assert!(
        !member_paused_then_dispatch(Point::ParkBegin, Mutation::SkipRecheck),
        "the scenario must be able to see the lost wake-up"
    );
}

#[test]
fn the_second_interleaving_stalls_when_the_members_sleep_drops_the_token() {
    let _w = watchdog();
    assert!(
        !member_paused_then_dispatch(Point::ParkChecked, Mutation::DropToken),
        "the scenario must be able to see the lost wake-up"
    );
}

#[test]
fn a_leader_paused_between_bumping_and_reading_parked_does_not_lose_the_member() {
    let _w = watchdog();
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _reset = Reset;
    PARKS.store(0, Ordering::SeqCst);
    let (raised, wake) = (Handle::new(), Handle::new());
    install([(Point::ParkRaised, &raised), (Point::WakeBegin, &wake)]);
    let team = team();
    wait_first_park();
    raised.arm();
    let hits = AtomicUsize::new(0);
    run_section(&team, &hits); // A: the member wakes, re-parks, meets the pause
    raised.wait_reached();
    // The leader of B bumps the generation, then pauses before reading `parked`.
    wake.arm();
    let (done_tx, done_rx) = channel();
    // The `Team` stays here; its token dispatches from the other thread.
    let (exec, hits_ref) = (team.exec(2), &hits);
    std::thread::scope(|s| {
        s.spawn(move || {
            run_on(exec, hits_ref);
            let _ = done_tx.send(());
        });
        wake.wait_reached();
        // The member now re-checks: it must see the new generation.
        raised.release();
        std::thread::sleep(Duration::from_millis(50));
        wake.release();
        assert!(done_rx.recv_timeout(Duration::from_secs(2)).is_ok());
    });
    assert_eq!(hits.load(Ordering::SeqCst), 4);
}

/// The opening of a team scope pre-wakes a member that is stopped between its last
/// check and its sleep, and does not wait for it: the scope runs and ends while the
/// member is still stopped there. The pre-wake is not lost either: once it goes on,
/// the member leaves its park with no section published, and parks again.
#[test]
fn a_scope_opens_while_a_member_is_stopped_on_its_way_to_sleep() {
    let _w = watchdog();
    if std::thread::available_parallelism().map_or(1, |n| n.get()) < 2 {
        eprintln!("skipped: an oversubscribed scope pre-wakes nobody");
        return;
    }
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _reset = Reset;
    PARKS.store(0, Ordering::SeqCst);
    let (paused, unused) = (Handle::new(), Handle::new());
    install([(Point::ParkChecked, &paused), (Point::WakeBegin, &unused)]);
    let team = team();
    wait_first_park();
    paused.arm();
    let hits = AtomicUsize::new(0);
    run_section(&team, &hits); // the member wakes, re-parks, meets the pause
    paused.wait_reached();
    let parks = PARKS.load(Ordering::SeqCst);

    let (done_tx, done_rx) = channel();
    let opened = std::thread::scope(|s| {
        let pauser = paused.pauser.clone();
        let waited = s.spawn(move || {
            let opened = done_rx.recv_timeout(Duration::from_secs(2)).is_ok();
            // Also when the scope does wait for the member: then it can end.
            pauser.release();
            opened
        });
        // On the leader's thread: elsewhere the scope has one CPU, and an
        // oversubscribed scope pre-wakes nobody.
        team.exec(2)
            .team(|_| {})
            .expect("a team token opens its scope");
        let _ = done_tx.send(()); // nobody receives it when the scope waited
        waited.join().unwrap()
    });
    assert!(opened, "the scope waited for the member");
    let start = std::time::Instant::now();
    while PARKS.load(Ordering::SeqCst) == parks {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "the pre-wake was lost"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    run_section(&team, &hits);
    assert_eq!(hits.load(Ordering::SeqCst), 4, "both sections ran fully");
}
