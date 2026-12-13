//! The staged wait of `crate::park::Waiter` (`docs/design/waiting.md`).

use crate::park::{Step, Waiter};

/// Steps until the waiter says sleep; the number of `Poll` steps before it.
fn polls_until_sleep(w: &mut Waiter) -> u32 {
    let mut n = 0;
    while w.step() == Step::Poll {
        n += 1;
        assert!(n < 10_000_000, "never sleeps");
    }
    n
}

#[test]
fn a_wait_spins_its_budget_then_yields_sixteen_times_then_sleeps() {
    for budget in [0u32, 1, 63, 64, 1000] {
        let mut w = Waiter::new(budget);
        assert_eq!(polls_until_sleep(&mut w), budget + 16, "budget {budget}");
        assert!(w.slept());
        // It stays asleep-ready: every further step says sleep.
        assert_eq!(w.step(), Step::Sleep);
    }
}

#[test]
fn a_descheduled_spinner_keeps_its_budget() {
    // Nothing reads a clock: a waiter that was off its CPU for a while spins
    // exactly as many polls as one that was not (libgomp's waits).
    let mut w = Waiter::new(1_000);
    for _ in 0..64 {
        assert_eq!(w.step(), Step::Poll);
    }
    std::thread::sleep(std::time::Duration::from_millis(2));
    assert_eq!(polls_until_sleep(&mut w), 1_000 - 64 + 16);
}

#[test]
fn the_process_throttles_its_waits_while_its_participants_outnumber_its_cpus() {
    use crate::awake::Pressure;
    use crate::park::THROTTLED_POLLS;

    let pressure = Pressure::new();
    assert!(!pressure.is_oversubscribed());
    assert_eq!(pressure.throttle(300_000), 300_000);

    // One team of 4 on 4 CPUs fits: not throttled.
    pressure.enlist_with(4, 4);
    assert!(!pressure.is_oversubscribed());
    assert_eq!(pressure.throttle(300_000), 300_000);

    // A second team of 2 pushes participants to 6 > 4: every episode is capped
    // at `THROTTLED_POLLS`, while smaller budgets are kept.
    pressure.enlist_with(2, 4);
    assert!(pressure.is_oversubscribed());
    assert_eq!(pressure.throttle(300_000), THROTTLED_POLLS);
    assert_eq!(pressure.throttle(10), 10, "a smaller budget is kept");

    // Once the second team leaves (4 <= 4), waits are unthrottled again.
    pressure.delist(2);
    assert!(!pressure.is_oversubscribed());
    assert_eq!(pressure.throttle(300_000), 300_000);

    // The widest CPU set seen stands: a narrower mask does not shrink it,
    // while a wider mask raises it.
    pressure.enlist_with(2, 2); // 6 > 4
    assert!(pressure.is_oversubscribed());
    pressure.enlist_with(2, 8); // 8 <= 8
    assert!(!pressure.is_oversubscribed());
    assert_eq!(pressure.throttle(300_000), 300_000);
}

#[test]
fn a_wait_without_a_waker_naps_after_its_spin_and_yields() {
    use crate::awake::{Nap, Pressure, NAP};
    use crate::park::THROTTLED_POLLS;

    let pressure = Pressure::new();
    for budget in [0u32, 1, 10, 200] {
        let mut nap = Nap::with_pressure(budget, &pressure);
        let mut sleeps = Vec::new();
        // `budget` spin polls plus 16 yields: no sleep yet.
        for _ in 0..budget + 16 {
            nap.poll_with(|d| sleeps.push(d));
        }
        assert!(sleeps.is_empty(), "budget {budget} slept early: {sleeps:?}");
        // Every further poll sleeps for `NAP`.
        nap.poll_with(|d| sleeps.push(d));
        nap.poll_with(|d| sleeps.push(d));
        assert_eq!(sleeps, vec![NAP, NAP], "budget {budget}");
    }

    // Under process pressure, a larger budget naps after `THROTTLED_POLLS` + 16.
    pressure.enlist_with(5, 4);
    let mut nap = Nap::with_pressure(300_000, &pressure);
    let mut sleeps = Vec::new();
    for _ in 0..THROTTLED_POLLS + 16 {
        nap.poll_with(|d| sleeps.push(d));
    }
    assert!(sleeps.is_empty(), "throttled nap slept early: {sleeps:?}");
    nap.poll_with(|d| sleeps.push(d));
    assert_eq!(sleeps, vec![NAP]);
}
