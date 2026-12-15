//! Ledger: team participants count as live tasks, never more than the budget.
#![cfg(all(feature = "parallel", feature = "ledger"))]

use std::time::Duration;
use threadteam::{ledger, Exec, Pool};

/// A hang is a failure: abort the whole process if the test body stalls.
fn watchdog() -> impl Drop {
    struct Stop(std::sync::mpsc::Sender<()>);
    impl Drop for Stop {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        if rx.recv_timeout(Duration::from_secs(45)).is_err() {
            eprintln!("watchdog: test stalled");
            std::process::exit(101);
        }
    });
    Stop(tx)
}

fn pool(n: usize) -> Pool {
    Pool::builder()
        .threads(n)
        .idle_spin(Duration::ZERO)
        .acquire_timeout(Duration::from_secs(5))
        .build()
        .unwrap()
}

fn nap() {
    std::thread::sleep(Duration::from_millis(2));
}

#[test]
fn team_sections_and_nested_children_never_exceed_the_root_budget() {
    let _w = watchdog();
    let pool = pool(8);
    for budget in [2, 4, 8] {
        let mut exec = Exec::new(&pool, budget).unwrap();
        let root = exec.ledger_root().unwrap();
        exec.team(|mut team| {
            team.reborrow().run(|_, _| nap());
            team.reborrow().run_with(|p| {
                p.barrier().unwrap();
                nap();
            });
            team.fork(2, |_, child| {
                child.fork(2, |_, grand| {
                    grand.run(|_, _| nap());
                });
            });
        })
        .unwrap();
        assert!(ledger::max_live(root) <= budget, "budget {budget}");
        assert!(ledger::max_live(root) >= 1);
        assert_eq!(ledger::live(root), 0);
    }
}

#[test]
fn a_team_inside_a_fork_child_stays_within_the_budget() {
    let _w = watchdog();
    let pool = pool(8);
    let exec = Exec::new(&pool, 8).unwrap();
    let root = exec.ledger_root().unwrap();
    exec.fork(2, |_, mut child| {
        // Each child holds 4 slots: it leads a team of 4 or falls back.
        let _ = child.team(|team| team.run(|_, _| nap()));
    });
    assert!(ledger::max_live(root) <= 8);
    assert_eq!(ledger::live(root), 0);
}

#[test]
fn team_tokens_with_nested_forks_stay_within_the_budget() {
    let _w = watchdog();
    let pool = pool(8);
    let team = pool.into_team(8).unwrap();
    for budget in [1, 2, 3, 5, 8] {
        let exec = team.exec(budget);
        let root = exec.ledger_root().unwrap();
        exec.fork(5, |_, l1| {
            l1.fork(4, |_, l2| {
                l2.fork(3, |_, mut l3| {
                    nap();
                    l3.reborrow()
                        .for_ranges(10, std::num::NonZeroUsize::MIN, |_| nap());
                    let _ = l3.reborrow().broadcast(|_| nap());
                    l3.fork(2, |_, _| nap());
                });
            });
        });
        assert!(ledger::max_live(root) <= budget, "budget {budget}");
        assert!(ledger::max_live(root) >= 1);
        assert_eq!(ledger::live(root), 0);
    }
}

/// threadteam-rs#123: a shared token is set up at mint; an exclusive one by its
/// first parallel entry, once across reborrows, limits and children, and never
/// when it stays inline. Peak live tasks stay within the budget.
#[test]
fn team_activations_count_the_root_setup() {
    let _w = watchdog();
    let mut team = pool(8).into_team(8).expect("an idle pool");
    let wide = usize::from(team.size().get() > 1);
    {
        let exec = team.exec(8);
        assert_eq!(ledger::team_activations(exec.ledger_root().unwrap()), 1);
    }
    {
        let mut exec = team.exec_mut(8);
        let root = exec.ledger_root().unwrap();
        exec.reborrow().fork(1, |_, _| nap());
        exec.reborrow()
            .for_ranges(1, std::num::NonZeroUsize::MIN, |_| nap());
        exec.reborrow()
            .limit(std::num::NonZeroUsize::MIN)
            .fork(4, |_, _| nap());
        assert_eq!(ledger::team_activations(root), 0, "inline only");
        exec.reborrow()
            .fork(1, |_, child| child.fork(4, |_, _| nap()));
        assert_eq!(
            ledger::team_activations(root),
            wide,
            "an inline child fans out"
        );
        exec.reborrow()
            .fork(2, |_, child| child.fork(4, |_, _| nap()));
        exec.reborrow().team(|t| t.run(|_, _| nap())).unwrap();
        exec.fork(16, |_, _| nap());
        assert_eq!(ledger::team_activations(root), wide, "once per root");
        assert!(ledger::max_live(root) <= 8);
        assert_eq!(ledger::live(root), 0);
    }
    let exec = team.exec_mut(8);
    let root = exec.ledger_root().unwrap();
    drop(exec);
    assert_eq!(ledger::team_activations(root), 0, "minted and dropped");
}
