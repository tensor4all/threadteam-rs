//! Test-only counters of the leadership work a [`Team`](crate::Team) root
//! performs on the calling thread (threadteam-rs#123).
//!
//! Each counter is a `const`-initialised thread-local `Cell`, compiled only
//! for the crate's own unit tests; outside them [`hit`] is an empty inline
//! function, so no build a consumer makes carries any of it.

/// One kind of leadership work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum Probe {
    /// A lock of the team's leader gate (`exec`, `try_exec`, token drop).
    GateLock = 0,
    /// A read of the calling thread's id for the gate.
    ThreadId,
    /// A notification of a thread waiting at the gate.
    Notify,
    /// A pin owner id allocated for a token (`pin::next_owner`).
    OwnerAlloc,
    /// A pin owner released at token drop (`pin::release`).
    OwnerRelease,
    /// An oversubscription probe (`pin::oversubscribed`).
    Oversubscribed,
    /// A spin-budget update of member slots (`Awake::set_spin_budget`).
    SpinBudget,
    /// A width priced by `Exec::width_for` / `width_for_split`.
    WidthProbe,
}

#[cfg(test)]
const KINDS: usize = 8;

#[cfg(test)]
std::thread_local! {
    static COUNTS: [core::cell::Cell<usize>; KINDS] =
        const { [const { core::cell::Cell::new(0) }; KINDS] };
}

/// Counts one `probe` on the calling thread (unit tests only).
#[inline(always)]
pub(crate) fn hit(probe: Probe) {
    #[cfg(test)]
    COUNTS.with(|c| c[probe as usize].set(c[probe as usize].get() + 1));
    #[cfg(not(test))]
    let _ = probe;
}

/// The counts of every kind on the calling thread so far.
#[cfg(test)]
pub(crate) fn snapshot() -> [usize; KINDS] {
    COUNTS.with(|c| core::array::from_fn(|k| c[k].get()))
}

/// The leadership work (every kind but `WidthProbe`) done on the calling
/// thread while `f` ran.
#[cfg(test)]
pub(crate) fn leadership_during<R>(f: impl FnOnce() -> R) -> (R, [usize; KINDS - 1]) {
    let before = snapshot();
    let r = f();
    let after = snapshot();
    (r, core::array::from_fn(|k| after[k] - before[k]))
}

/// Widths priced on the calling thread while `f` ran.
#[cfg(test)]
pub(crate) fn width_probes_during<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let k = Probe::WidthProbe as usize;
    let before = snapshot()[k];
    let r = f();
    (r, snapshot()[k] - before)
}
