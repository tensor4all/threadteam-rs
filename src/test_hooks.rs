//! Test-only hooks into the park/wake handshake (feature `test-hooks`).
//!
//! A hook pauses a thread at a chosen point of the handshake so that a test
//! can force an interleaving; a mutation breaks one rule of the protocol to
//! show that the forced interleaving does catch the breakage. Global state:
//! tests that use it must run one at a time (they live in their own test
//! binary and take a lock). Not part of the supported API.

pub use crate::park::{Mutation, Point};
use crate::pool::Pool;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

type Hook = Arc<dyn Fn(Point) + Send + Sync>;

static HOOK: RwLock<Option<Hook>> = RwLock::new(None);
static MUTATION: AtomicU8 = AtomicU8::new(0);

/// Installs (or clears) the hook called at every [`Point`], on the thread that
/// reaches it. The hook must not park its thread (a channel's `recv` does): at
/// [`Point::ParkChecked`] that would consume the token of a wake.
pub fn set_hook(hook: Option<Hook>) {
    *HOOK.write().unwrap_or_else(PoisonError::into_inner) = hook;
}

/// Selects a protocol breakage (or none).
pub fn set_mutation(m: Mutation) {
    MUTATION.store(
        match m {
            Mutation::None => 0,
            Mutation::SkipRecheck => 1,
            Mutation::DropToken => 2,
        },
        Ordering::SeqCst,
    );
}

pub(crate) fn mutation() -> Mutation {
    match MUTATION.load(Ordering::SeqCst) {
        1 => Mutation::SkipRecheck,
        2 => Mutation::DropToken,
        _ => Mutation::None,
    }
}

pub(crate) fn fire(point: Point) {
    let hook = HOOK.read().unwrap_or_else(PoisonError::into_inner).clone();
    if let Some(hook) = hook {
        hook(point);
    }
}

/// A correct wake-up of every parked member of `pool`, to recover a test that
/// deliberately stalled the protocol.
pub fn wake_parked(pool: &Pool) {
    pool.awake.wake_parked();
}

/// `usize::MAX`: no override.
static FANOUT: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Forces the shape of every team section: `Some(0)` (or 1) flat, `Some(f)` a
/// two-level publish and join of `f` groups (clamped to the section, flat when
/// it has fewer than four dispatched members), `None` the pool's own choice.
pub fn set_fanout(fanout: Option<usize>) {
    FANOUT.store(fanout.unwrap_or(usize::MAX), Ordering::SeqCst);
}

pub(crate) fn fanout() -> Option<usize> {
    let f = FANOUT.load(Ordering::Relaxed);
    (f != usize::MAX).then_some(f)
}

static GROUP_PUBLISHES: AtomicUsize = AtomicUsize::new(0);

/// Group heads that published a section to the rest of their group so far, so
/// that a test can see the two-level path ran.
pub fn group_publishes() -> usize {
    GROUP_PUBLISHES.load(Ordering::SeqCst)
}

pub(crate) fn count_group_publish() {
    GROUP_PUBLISHES.fetch_add(1, Ordering::SeqCst);
}

/// Members of `pool` asleep in their parker now, so that a test can wait until
/// they are all parked instead of sleeping for a guessed time.
pub fn parked_members(pool: &Pool) -> usize {
    pool.awake.parked_members()
}
