//! The park/wake handshakes of a team, and the latch a worker of another pool
//! waits on after submitting work ([`Latch`]), isolated so that they can be
//! model-checked with `loom`; the members' handshake is also driven by test hooks.
//!
//! A thread that found nothing to do sleeps here; whoever changes the state it
//! waits on wakes it. Two kinds, one protocol:
//!
//! * [`SlotParker`]: the one member that owns a slot waits for its leader (a
//!   generation, a reservation state, the lent flag). It sleeps in
//!   `std::thread::park`, and a wake takes no lock (on a Unix without futexes
//!   `std` uses a mutex in `unpark`).
//! * [`Parker`]: any number of threads wait for a section (its join, its
//!   barrier). They sleep on a condition variable.
//!
//! The rules:
//!
//! 1. A sleeper raises `parked` (an acquire-release increment), re-checks the
//!    state it waits on, and sleeps only while the state is unchanged; it lowers
//!    `parked` when it leaves.
//! 2. A waker changes the state (SeqCst), then reads `parked` with an
//!    acquire-release `fetch_add(0)`. If it is nonzero, it notifies.
//!
//! Either the sleeper's re-check sees the new state, or the waker sees `parked`.
//! What is left is a notification that falls between the re-check and the sleep.
//! An `unpark` there leaves its token on the thread, so the `park` that follows
//! returns at once: the waker never waits for the member. A condition variable
//! keeps no token, so a `Parker`'s sleeper re-checks under `lock`, and the waker
//! takes and drops `lock` before it notifies: it waits for a sleeper that is
//! between its re-check and its wait.
//!
//! The argument uses the modification order of `parked` (both sides are
//! read-modify-writes) and release sequences, not a total order of SeqCst
//! accesses, because `loom` does not model the latter and the exact code is
//! model-checked. With nobody parked a wake is one uncontended atomic
//! read-modify-write.

use crate::sync::{thread, AtomicBool, AtomicUsize, Condvar, Mutex, Ordering};
use std::sync::OnceLock;

/// Places in the handshake of a [`SlotParker`] where a test can pause a thread
/// (feature `test-hooks`).
#[doc(hidden)]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    /// Member: decided to sleep, `parked` not yet raised.
    ParkBegin,
    /// Member: `parked` raised, state not yet re-checked.
    ParkRaised,
    /// Member: state re-checked and still unchanged, sleep not yet entered.
    ParkChecked,
    /// Leader: state changed, `parked` not yet read.
    WakeBegin,
}

/// Deliberate protocol breakages, to show that the hook tests can fail
/// (feature `test-hooks`).
#[doc(hidden)]
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutation {
    None,
    /// The member does not re-check the state before its first sleep.
    SkipRecheck,
    /// The member drops a wake that came between its re-check and its sleep, as
    /// a notification that leaves no token would be lost.
    DropToken,
}

#[inline]
fn hook(_point: Point) {
    #[cfg(feature = "test-hooks")]
    crate::test_hooks::fire(_point);
}

#[inline]
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
fn skip_recheck() -> bool {
    #[cfg(feature = "test-hooks")]
    {
        crate::test_hooks::mutation() == Mutation::SkipRecheck
    }
    #[cfg(not(feature = "test-hooks"))]
    {
        false
    }
}

#[inline]
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
fn drop_token() {
    #[cfg(feature = "test-hooks")]
    if crate::test_hooks::mutation() == Mutation::DropToken {
        std::thread::park_timeout(std::time::Duration::ZERO);
    }
}

/// Where the threads that wait for a section sleep: leaders in its join,
/// participants in its barrier.
#[doc(hidden)]
pub struct Parker {
    lock: Mutex<()>,
    cv: Condvar,
    /// Threads inside (or entering) `park_while`.
    parked: AtomicUsize,
}

impl Default for Parker {
    fn default() -> Self {
        Self::new()
    }
}

impl Parker {
    /// A parker. The lock and the condition variable are touched once here:
    /// some platforms allocate them lazily on first use, and no later park or
    /// wake should allocate.
    pub fn new() -> Self {
        let p = Parker {
            lock: Mutex::new(()),
            cv: Condvar::new(),
            parked: AtomicUsize::new(0),
        };
        drop(p.lock.lock().unwrap_or_else(|e| e.into_inner()));
        p.cv.notify_all();
        p
    }

    /// Sleeps while `still_waiting()` holds. The state it reads must be
    /// changed with SeqCst before `wake`.
    pub fn park_while(&self, still_waiting: impl Fn() -> bool) {
        self.parked.fetch_add(1, Ordering::AcqRel);
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while still_waiting() {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        drop(guard);
        self.parked.fetch_sub(1, Ordering::AcqRel);
    }

    /// Wakes every parked thread; call after changing the state they wait on. It
    /// can wait for a sleeper that is between its re-check and its wait.
    pub fn wake(&self) {
        if any_parked(&self.parked) {
            drop(self.lock.lock().unwrap_or_else(|e| e.into_inner()));
            self.cv.notify_all();
        }
    }
}

/// The waker's read of `parked`, after it changed the state.
///
/// A read-modify-write, not a load: it joins the modification order of `parked`,
/// so either it follows a sleeper's increment (and sees it) or that increment
/// reads from it and then sees the new state. This relies on release sequences
/// only, not on a total order of SeqCst accesses (which `loom` does not model).
#[inline]
fn any_parked(parked: &AtomicUsize) -> bool {
    parked.fetch_add(0, Ordering::AcqRel) != 0
}

/// Where the member of one slot sleeps. Only one thread ever parks here: the
/// worker whose index is the slot's, for the life of the pool.
///
/// A [`wake`](Self::wake) never waits for the member, wherever that is in
/// [`park_while`](Self::park_while): it is atomic operations and, for a member
/// that sleeps, the system call that wakes it. (So is `std`'s `unpark` on Linux,
/// macOS and Windows; on a Unix without futexes it is a mutex and a condition
/// variable inside `std`.)
///
/// A wake that comes while the member leaves can leave a token on its thread. The
/// next `park` there returns early, which every caller of `std::thread::park` has
/// to expect; the loop here only re-checks.
#[doc(hidden)]
pub struct SlotParker {
    /// The member is inside (or entering) `park_while`: 0 or 1.
    parked: AtomicUsize,
    /// The member's thread, stored before it first raises `parked`.
    member: OnceLock<thread::Thread>,
}

impl Default for SlotParker {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotParker {
    /// A parker nobody has slept on yet.
    pub fn new() -> Self {
        SlotParker {
            parked: AtomicUsize::new(0),
            member: OnceLock::new(),
        }
    }

    /// Sleeps while `still_waiting()` holds. The state it reads must be
    /// changed by the leader with SeqCst before `wake`. Always called by the same
    /// thread.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub fn park_while(&self, still_waiting: impl Fn() -> bool) {
        let member = self.member.get_or_init(thread::current);
        debug_assert_eq!(
            member.id(),
            thread::current().id(),
            "one thread parks on a slot"
        );
        hook(Point::ParkBegin);
        self.parked.fetch_add(1, Ordering::AcqRel);
        hook(Point::ParkRaised);
        let mut first = true;
        while (first && skip_recheck()) || still_waiting() {
            first = false;
            hook(Point::ParkChecked);
            drop_token();
            thread::park();
        }
        self.parked.fetch_sub(1, Ordering::AcqRel);
    }

    /// Whether the member is parked here now: a hint, not a synchronization (it
    /// may park or wake right after), so a plain load. It reads the line
    /// the [`wake`](Self::wake) that follows reads anyway (LLVM lowers that
    /// `fetch_add(0)` to a fence and a load on x86-64), and writes nothing.
    pub fn parked_hint(&self) -> bool {
        self.parked.load(Ordering::Relaxed) != 0
    }

    /// Wakes the member if it is parked, without waiting for it; call after
    /// changing the state it waits on.
    pub fn wake(&self) {
        hook(Point::WakeBegin);
        if any_parked(&self.parked) {
            // Stored: the read above saw the increment that followed the store.
            if let Some(member) = self.member.get() {
                member.unpark();
            }
        }
    }
}

/// The pre-wake of one parked member: a generation that means "a section is
/// likely soon", and no work.
///
/// A leader that opens a team scope advances it ([`advance`](Self::advance))
/// and does not wait. The member remembers the value its wait episode began
/// with, and its park ends once the value differs: it then starts a new episode
/// (spin, yields, sleep), so that the scope's sections find it awake. A
/// pre-wake that comes while the member still spins makes its next park
/// return at once, which also gives it a new episode.
///
/// Nothing depends on a pre-wake for correctness: a member that misses one is
/// woken by the publication of its next section, through the same [`SlotParker`].
#[doc(hidden)]
pub struct WakeGen(AtomicUsize);

impl Default for WakeGen {
    fn default() -> Self {
        Self::new()
    }
}

impl WakeGen {
    /// No pre-wake yet.
    pub fn new() -> Self {
        WakeGen(AtomicUsize::new(0))
    }

    /// Leader: ends the park of the member that sleeps on `parker`, without
    /// waiting for it ([`SlotParker::wake`]).
    pub fn advance(&self, parker: &SlotParker) {
        // SeqCst: the state change of the park/wake protocol (rule 2).
        self.0.fetch_add(1, Ordering::SeqCst);
        parker.wake();
    }

    /// Member: the generation now. Read when a wait episode begins, and again
    /// as part of the condition it sleeps on.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub fn current(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

// ---------------------------------------------------------------------------
// Staged waits (`docs/design/waiting.md`): libgomp's waits. A bounded spin of
// polls, a few yields, then a sleep on a `Parker`. The join and the barrier of
// a section use them through [`Completion`] and [`Barrier`], which are the
// exact code `loom` checks.

/// Spin budget, in polls, of a wait in a statically oversubscribed scope (more
/// participants than CPUs in the caller's set). libgomp's throttled spin count
/// has the same value.
pub(crate) const THROTTLED_POLLS: u32 = 100;

/// Yields between the spin and the sleep. Each lets a thread queued on the same
/// CPU run without a futex round trip.
const YIELD_POLLS: u32 = if cfg!(loom) { 0 } else { 16 };

/// What a waiting thread does after one [`Waiter::step`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// It polled (spun or yielded); poll the condition again.
    Poll,
    /// The spin and the yields are spent: sleep until woken.
    Sleep,
}

/// One wait episode: up to `budget` spin polls (one PAUSE, or YIELD on
/// aarch64, each), then [`YIELD_POLLS`] yields, then sleep.
///
/// The budget is a count, as libgomp's `GOMP_SPINCOUNT`: a waiter that is
/// descheduled does not spend it while it waits for its CPU. Nothing in the
/// poll loop reads a clock.
#[doc(hidden)]
pub struct Waiter {
    budget: u32,
    polls: u32,
    yields: u32,
    slept: bool,
}

impl Waiter {
    /// A wait episode with a spin of `budget` polls.
    pub fn new(budget: u32) -> Self {
        Waiter {
            budget,
            polls: 0,
            yields: 0,
            slept: false,
        }
    }

    /// Whether the episode reached its sleep phase.
    pub fn slept(&self) -> bool {
        self.slept
    }

    /// One poll of the episode; [`Step::Sleep`] once the spin and the yields
    /// are spent (and on every call after that).
    #[inline]
    pub fn step(&mut self) -> Step {
        if self.polls < self.budget {
            self.polls += 1;
            std::hint::spin_loop();
            return Step::Poll;
        }
        if self.yields < YIELD_POLLS {
            self.yields += 1;
            std::thread::yield_now();
            return Step::Poll;
        }
        self.slept = true;
        Step::Sleep
    }
}

#[repr(align(128))]
struct Pad<T>(T);

/// The dispatched shares of a section that have not finished. The leader's
/// join waits on it; the member that finishes the last share wakes the leader.
#[doc(hidden)]
pub struct Completion {
    remaining: Pad<AtomicUsize>,
}

impl Completion {
    /// `n` shares outstanding.
    pub fn new(n: usize) -> Self {
        Completion {
            remaining: Pad(AtomicUsize::new(n)),
        }
    }

    /// Whether every share has finished.
    pub fn is_done(&self) -> bool {
        self.remaining.0.load(Ordering::Acquire) == 0
    }

    /// One share finished; the last one wakes a sleeping leader through `sync`.
    ///
    /// # Safety
    ///
    /// `this` is valid when called. It is not dereferenced after the decrement,
    /// because the leader may free it as soon as it observes zero; `sync` must
    /// outlive the call independently of `this`.
    pub unsafe fn finish(this: *const Completion, sync: Option<&Parker>) {
        // SeqCst: the state change of the `Parker` protocol (rule 2).
        if (*this).remaining.0.fetch_sub(1, Ordering::SeqCst) == 1 {
            if let Some(sync) = sync {
                sync.wake();
            }
        }
    }

    /// Waits until every share has finished: spin, yield, then sleep on `sync`.
    pub fn wait(&self, sync: Option<&Parker>, waiter: &mut Waiter) {
        while !self.is_done() {
            if waiter.step() == Step::Sleep {
                match sync {
                    Some(sync) => sync.park_while(|| self.remaining.0.load(Ordering::SeqCst) != 0),
                    None => std::hint::spin_loop(),
                }
            }
        }
    }
}

/// The counter of one group of a two-level section: the members of the group
/// decrement it, and the one that brings it to zero finishes the section's
/// root [`Completion`] in the group's name (a combining tree of two levels).
/// Lives in the pool's member slots, not in the section, and is armed by the
/// group's head before it publishes the section to the rest of the group.
#[doc(hidden)]
pub struct Group {
    remaining: Pad<AtomicUsize>,
}

impl Default for Group {
    fn default() -> Self {
        Self::new()
    }
}

impl Group {
    /// An unarmed group.
    pub fn new() -> Self {
        Group {
            remaining: Pad(AtomicUsize::new(0)),
        }
    }

    /// `n` members outstanding. The head calls this before the publication that
    /// lets the other members see the group; the previous use of the counter
    /// ended before that publication (its root reached zero first).
    pub fn arm(&self, n: usize) {
        self.remaining.0.store(n, Ordering::Relaxed);
    }

    /// One member finished; the last one finishes `root` for the whole group.
    ///
    /// AcqRel: the last decrement acquires every earlier member's writes and
    /// releases them through the root's SeqCst decrement to the leader.
    ///
    /// # Safety
    ///
    /// As [`Completion::finish`] for `root`: valid when called, not dereferenced
    /// after its decrement, and `sync` outlives the call independently of it.
    pub unsafe fn finish(&self, root: *const Completion, sync: Option<&Parker>) {
        if self.remaining.0.fetch_sub(1, Ordering::AcqRel) == 1 {
            Completion::finish(root, sync);
        }
    }
}

/// A one-shot flag that a single thread sleeps on until another thread sets it.
///
/// A worker of another pool that submitted work to a pool waits here, so it
/// runs nothing while it waits, in particular no job of its own pool. The wait
/// is `thread::park` in a loop on the flag: an `unpark` that comes before the
/// `park` leaves a token, so the `park` returns
/// and the loop sees the flag; a spurious return only rechecks it. A token
/// left on the thread before the wait makes its first `park` return early,
/// which the loop treats as spurious; `std::thread::park`'s contract already
/// forbids calling unknown code, such as an entry of this crate, between
/// setting up a park and parking, so no such token is owed to a later `park`.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub struct Latch {
    done: AtomicBool,
    /// The thread that created the latch, the only one that may wait on it.
    owner: thread::ThreadId,
}

impl Default for Latch {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
impl Latch {
    /// An unset latch, owned by the calling thread.
    pub fn new() -> Self {
        Self::owned_by(&thread::current())
    }

    /// An unset latch owned by `owner`, which must be the calling thread; for a
    /// caller that already holds its own handle.
    pub fn owned_by(owner: &thread::Thread) -> Self {
        debug_assert_eq!(
            owner.id(),
            thread::current().id(),
            "a latch is owned by the thread that creates it"
        );
        Latch {
            done: AtomicBool::new(false),
            owner: owner.id(),
        }
    }

    /// Sleeps until the store of [`set`](Self::set) is visible; `set`'s
    /// `unpark` may land after this returns. Must be called by the thread that
    /// created the latch, which is the one `set` is given.
    pub fn wait(&self) {
        debug_assert_eq!(
            thread::current().id(),
            self.owner,
            "a latch is waited on by the thread that created it"
        );
        while !self.done.load(Ordering::Acquire) {
            thread::park();
        }
    }

    /// Sets the latch and wakes `waiter`.
    ///
    /// Everything the setter wrote before the call is visible to the waiter
    /// once its `wait` returns (the Release store pairs with the Acquire load).
    ///
    /// # Safety
    ///
    /// `this` is valid when called. It is not dereferenced after the store,
    /// because the waiter may free it as soon as it observes the flag; the
    /// wake uses `waiter`, which the caller owns. `waiter` is the thread that
    /// created `this` and waits on it.
    pub unsafe fn set(this: *const Latch, waiter: thread::Thread) {
        debug_assert_eq!(
            waiter.id(),
            (*this).owner,
            "a latch wakes the thread that created it"
        );
        // The store goes through `&AtomicBool`, a reference that lives until
        // `store` returns, after the waiter may have freed the latch: the same
        // pattern as `Completion::finish` here, rayon-core's `CoreLatch::set`,
        // and the `Arc::drop` case of
        // https://github.com/rust-lang/rust/issues/55005.
        (*this).done.store(true, Ordering::Release);
        waiter.unpark();
    }
}

/// The sense-reversing barrier of a section's participants.
#[doc(hidden)]
pub struct Barrier {
    size: usize,
    arrived: Pad<AtomicUsize>,
    epoch: Pad<AtomicUsize>,
}

impl Barrier {
    /// A barrier over `size` participants.
    pub fn new(size: usize) -> Self {
        Barrier {
            size,
            arrived: Pad(AtomicUsize::new(0)),
            epoch: Pad(AtomicUsize::new(0)),
        }
    }

    /// Waits until all `size` participants arrived, or `cancelled` is raised
    /// (then `false`). The last arrival opens the barrier and wakes sleepers
    /// through `sync`; whoever raises `cancelled` must wake `sync` too.
    pub fn arrive(
        &self,
        cancelled: &AtomicBool,
        sync: Option<&Parker>,
        waiter: &mut Waiter,
    ) -> bool {
        if cancelled.load(Ordering::Acquire) {
            return false;
        }
        if self.size == 1 {
            return true;
        }
        let epoch = self.epoch.0.load(Ordering::Acquire);
        if self.arrived.0.fetch_add(1, Ordering::AcqRel) + 1 == self.size {
            self.arrived.0.store(0, Ordering::Relaxed);
            // SeqCst: the state change of the `Parker` protocol (rule 2).
            self.epoch.0.store(epoch.wrapping_add(1), Ordering::SeqCst);
            if let Some(sync) = sync {
                sync.wake();
            }
            return true;
        }
        loop {
            if self.epoch.0.load(Ordering::Acquire) != epoch {
                return true;
            }
            if cancelled.load(Ordering::Acquire) {
                return false;
            }
            if waiter.step() == Step::Sleep {
                match sync {
                    Some(sync) => sync.park_while(|| {
                        self.epoch.0.load(Ordering::SeqCst) == epoch
                            && !cancelled.load(Ordering::SeqCst)
                    }),
                    None => std::hint::spin_loop(),
                }
            }
        }
    }
}
