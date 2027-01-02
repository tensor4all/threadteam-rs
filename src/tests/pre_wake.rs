//! The pre-wake of parked members at the opening of a team scope
//! (`Awake::pre_wake`, threadteam-rs#154).

use crate::{Pool, ProcBind, Team};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// A team whose members go to sleep soon after their last section. Unpinned, so
/// that the host's CPU count does not matter.
fn sleepy_team(width: usize) -> Team {
    Pool::builder()
        .threads(width)
        .spin_polls(100)
        .proc_bind(&[ProcBind::Unpinned])
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(width)
        .expect("an idle pool")
}

fn wait_for(what: &str, cond: impl Fn() -> bool) {
    let start = Instant::now();
    while !cond() {
        assert!(start.elapsed() < Duration::from_secs(20), "never: {what}");
        std::thread::sleep(Duration::from_micros(200));
    }
}

fn members(pool: &Pool) -> std::ops::Range<usize> {
    0..pool.awake.len_slots()
}

fn parked(pool: &Pool) -> usize {
    let aw = &pool.awake;
    members(pool).filter(|&id| aw.is_parked(id)).count()
}

/// Pre-wakes of all slots so far. Making a `Team` opens a scope of its own, so a
/// test compares with the count before its scope.
fn pre_wakes(pool: &Pool) -> usize {
    let aw = &pool.awake;
    members(pool).map(|id| aw.pre_wakes(id)).sum()
}

fn parks(team: &Team) -> u64 {
    team.pool().wait_counters().member_parks
}

/// Whether the calling thread may use `n` CPUs: a narrower set makes the scope
/// oversubscribed, and such a scope wakes nobody.
fn fits(n: usize) -> bool {
    !crate::pin::oversubscribed(n)
}

/// Opening a scope wakes every parked member, with no section published and
/// nothing for the leader to wait for: each leaves its park, spins one episode,
/// and parks again while the scope is still open.
#[test]
fn a_team_scope_wakes_its_parked_members_without_a_section() {
    if !fits(3) {
        return;
    }
    let team = sleepy_team(3);
    wait_for("both members park", || parked(team.pool()) == 2);
    let (sections, before) = (team.pool().awake.generations(), parks(&team));
    let woken = pre_wakes(team.pool());
    team.exec(3)
        .team(|_scope| {
            assert_eq!(pre_wakes(team.pool()) - woken, 2, "each member once");
            wait_for("both members wake and park again", || {
                parks(&team) >= before + 2
            });
        })
        .unwrap();
    assert_eq!(team.pool().awake.generations(), sections, "no section");
}

/// The sections of a pre-woken scope run on every participant, also when the
/// members have gone back to sleep before the first one.
#[test]
fn sections_after_a_pre_wake_run_on_every_participant() {
    let team = sleepy_team(3);
    let hits = AtomicUsize::new(0);
    for round in 0..40 {
        wait_for("both members park", || parked(team.pool()) == 2);
        team.exec(3)
            .team(|mut scope| {
                if round % 2 == 1 {
                    std::thread::sleep(Duration::from_micros(300));
                }
                for _ in 0..2 {
                    scope.reborrow().run(|_, _| {
                        hits.fetch_add(1, Ordering::Relaxed);
                    });
                }
            })
            .unwrap();
    }
    assert_eq!(hits.into_inner(), 40 * 2 * 3);
}

/// A scope wakes only its own members: one over a narrower token leaves the rest
/// of the team asleep.
#[test]
fn a_narrow_scope_leaves_the_other_members_asleep() {
    if !fits(2) {
        return;
    }
    let team = sleepy_team(4);
    wait_for("three members park", || parked(team.pool()) == 3);
    let woken = pre_wakes(team.pool());
    team.exec(2).team(|_| {}).unwrap();
    assert_eq!(pre_wakes(team.pool()) - woken, 1);
}

/// A pre-wake of members that are awake writes nothing to their slots, also while
/// another member of the pool sleeps.
#[test]
fn awake_members_are_left_alone_while_others_sleep() {
    let team = sleepy_team(3);
    let pool = team.pool();
    let aw = &pool.awake;
    // Slot of the busy member plus one, then `DONE`.
    const DONE: usize = usize::MAX;
    let busy = AtomicUsize::new(0);
    team.exec(3)
        .team(|scope| {
            scope.split(&[1, 1], |c, _| {
                if c == 1 {
                    let id = rayon::current_thread_index().unwrap();
                    busy.store(id + 1, Ordering::SeqCst);
                    wait_for("the leader is done", || busy.load(Ordering::SeqCst) == DONE);
                    return;
                }
                wait_for("one member runs, the other parks", || {
                    busy.load(Ordering::SeqCst) != 0 && parked(pool) == 1
                });
                let id = busy.load(Ordering::SeqCst) - 1;
                let before = aw.pre_wakes(id);
                aw.pre_wake(&[id]);
                let after = aw.pre_wakes(id);
                busy.store(DONE, Ordering::SeqCst);
                assert_eq!(after, before);
            })
        })
        .unwrap()
        .unwrap();
}

/// An oversubscribed scope wakes nobody: its members would sleep again after a
/// few polls.
#[test]
fn an_oversubscribed_scope_wakes_nobody() {
    let cpus = std::thread::available_parallelism().unwrap().get();
    if cpus > 64 {
        return;
    }
    let team = sleepy_team(cpus + 1);
    wait_for("the members park", || parked(team.pool()) == cpus);
    let woken = pre_wakes(team.pool());
    team.exec(cpus + 1)
        .team(|_| assert_eq!(pre_wakes(team.pool()), woken))
        .unwrap();
}
