//! Reserved awake members: per-member dispatch slots, sections, acquisition.
//!
//! A *member* is a worker of the pool that runs a long-lived loop as one
//! Rayon job. While the loop runs, the worker serves no other Rayon job.
//! Each worker index owns one cache-line padded [`Slot`]:
//!
//! ```text
//! ABSENT --claim job--> RESERVED <--claim (CAS)-- IDLE
//!    ^                     |  release (store)      ^ |
//!    +---- idle timeout ---+-----------------------+ +-- YIELD (inside a Rayon job)
//! ```
//!
//! * `ABSENT`: no loop on this worker.
//! * `RESERVED`: owned by one leader; the member waits for `gen` (spin, yield,
//!   then park) and runs the section the leader published. It neither runs
//!   Rayon jobs nor leaves.
//! * `IDLE`: loop alive but unreserved; polls for the policy's idle time or
//!   the pool's spin budget, whichever ends first, then leaves (`ABSENT`).
//!   Claimable by a compare-and-swap, with no waiting.
//! * `YIELD`: an idle member inside `rayon::yield_now`; not claimable.
//! * `OWED`: unreserved, but the system refused to give the thread back the mask it
//!   had before its reservation. Not claimable and no Rayon jobs: the member only
//!   tries again, with sleeps, and is `IDLE` once it has its mask. While a plain
//!   `Exec::broadcast` or an `Exec::external` is under way it also serves the worker's
//!   own queue, where its job of that broadcast, or of a `rayon::broadcast` in the
//!   callback, is: nobody else can run it (`sched::broadcast`).
//!
//! A leader publishes a [`Section`] (a stack object) by writing its address
//! and an argument into the member's slot and bumping `gen`; the member runs
//! it and decrements the section's completion counter. Nothing is allocated
//! per dispatch. A member that parked sleeps on the [`SlotParker`] of its own slot,
//! and a leader wakes only the slots it changed: a section narrower than the
//! team never disturbs the members it does not use (a pool-wide parker woke
//! every sleeper on every publish, and the unused ones went back to sleep: a
//! futex round per section that grew with the number of unused members).
//!
//! No thread-local state is used: a member's identity is its slot index.

use crate::cost::{DispatchCosts, DispatchKind, WidthCosts};
use crate::error::{CalibrationError, Refused};
use crate::park::{Parker, SlotParker, WakeGen};
use crate::policy::WaitPolicy;
use core::num::NonZeroUsize;
use core::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::any::Any;
use std::sync::OnceLock;
use std::time::Duration;

/// Records a trace event for a member (`Some(slot)`) or a leader (`None`);
/// nothing without the feature `trace`.
macro_rules! trace {
    ($aw:expr, $id:expr, $kind:ident) => {
        #[cfg(feature = "trace")]
        $aw.trace.record($id, crate::trace::Kind::$kind);
    };
}

const ABSENT: usize = 0;
const IDLE: usize = 1;
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const YIELD: usize = 2;
const RESERVED: usize = 3;
const OWED: usize = 4;

/// Sleep of one poll in the sleep phase of a wait that has no waker
/// ([`Nap`]): the cold claim, `acquire`'s retry over yielding members, the
/// states a member loop is leaving, and a pool's drop waiting for its member
/// loops. Long enough to leave the CPU idle so the scheduler can move a
/// stacked thread there, short against the acquisition timeout.
pub(crate) const NAP: Duration = Duration::from_micros(50);

/// A staged wait for a condition that nobody wakes: the same spin of polls and
/// yields as a [`crate::park::Waiter`], then a [`NAP`] per poll instead of a
/// sleep on a `Parker` (`docs/design/waiting.md`).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) struct Nap(crate::park::Waiter);

#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
impl Nap {
    /// A wait with a spin of `budget` polls, throttled under process pressure
    /// ([`throttle`]).
    pub(crate) fn new(budget: u32) -> Self {
        Self::with_pressure(budget, &PROCESS_PRESSURE)
    }

    /// A wait with a spin of `budget` polls, throttled under `pressure`.
    pub(crate) fn with_pressure(budget: u32, pressure: &Pressure) -> Self {
        Nap(crate::park::Waiter::new(pressure.throttle(budget)))
    }

    /// One poll: a PAUSE, a yield, or a nap once both are spent.
    #[inline]
    pub(crate) fn poll(&mut self) {
        self.poll_with(std::thread::sleep);
    }

    /// One poll, invoking `sleep` with [`NAP`] once the spin and yields are
    /// spent. Separated from [`poll`](Self::poll) so tests can assert the
    /// exact poll and sleep schedule without reading a clock.
    #[inline]
    pub(crate) fn poll_with(&mut self, mut sleep: impl FnMut(Duration)) {
        if self.0.step() == crate::park::Step::Sleep {
            sleep(NAP);
        }
    }
}

// ---------------------------------------------------------------------------
// Process pressure (threadteam-rs#9): the participants of every live
// reservation in the process against the CPUs they run on. Two teams that each
// fit their CPU set can together outnumber it; every wait episode then starts
// with the throttled budget, as libgomp's do when its own threads outnumber the
// available CPUs.

/// Live participants against the widest CPU set a reservation was taken from.
pub(crate) struct Pressure {
    /// Leaders and reserved members of every live [`Reservation`].
    participants: AtomicUsize,
    /// Widest CPU set a reservation was taken from ([`crate::pin::available`]
    /// of the acquiring thread): the CPUs the process's teams may use.
    cpus: AtomicUsize,
    /// `participants > cpus`; read once per wait episode.
    over: AtomicBool,
}

impl Pressure {
    /// An empty tracker with zero participants and zero CPUs.
    pub(crate) const fn new() -> Self {
        Pressure {
            participants: AtomicUsize::new(0),
            cpus: AtomicUsize::new(0),
            over: AtomicBool::new(false),
        }
    }

    /// Recomputes `over` until it agrees with the counts it was read from, so
    /// a racing enlist and delist cannot leave it stale. Stores only on a
    /// change: every waiter reads the flag's line.
    fn update(&self) {
        loop {
            let over = self.participants.load(Ordering::SeqCst) > self.cpus.load(Ordering::SeqCst);
            if self.over.load(Ordering::SeqCst) != over {
                self.over.store(over, Ordering::SeqCst);
            }
            let again = self.participants.load(Ordering::SeqCst) > self.cpus.load(Ordering::SeqCst);
            if again == over {
                return;
            }
        }
    }

    /// `n` participants joined from a thread with `available_cpus` CPUs.
    pub(crate) fn enlist_with(&self, n: usize, available_cpus: usize) {
        self.cpus.fetch_max(available_cpus, Ordering::SeqCst);
        self.participants.fetch_add(n, Ordering::SeqCst);
        self.update();
    }

    /// `n` participants left.
    pub(crate) fn delist(&self, n: usize) {
        self.participants.fetch_sub(n, Ordering::SeqCst);
        self.update();
    }

    /// Whether participants outnumber `cpus`.
    #[inline]
    pub(crate) fn is_oversubscribed(&self) -> bool {
        self.over.load(Ordering::Relaxed)
    }

    /// The spin budget of one wait episode: `budget`, or
    /// [`crate::park::THROTTLED_POLLS`] when oversubscribed.
    #[inline]
    pub(crate) fn throttle(&self, budget: u32) -> u32 {
        if self.is_oversubscribed() {
            budget.min(crate::park::THROTTLED_POLLS)
        } else {
            budget
        }
    }
}

/// Process-wide pressure tracker for all live [`Reservation`]s.
static PROCESS_PRESSURE: Pressure = Pressure::new();

/// `n` participants joined the process's teams, from the calling thread.
fn enlist(n: usize) {
    PROCESS_PRESSURE.enlist_with(n, crate::pin::available());
}

/// `n` participants left the process's teams.
fn delist(n: usize) {
    PROCESS_PRESSURE.delist(n);
}

/// The spin budget of one wait episode: `budget`, or
/// [`crate::park::THROTTLED_POLLS`] when the process is oversubscribed.
#[inline]
pub(crate) fn throttle(budget: u32) -> u32 {
    PROCESS_PRESSURE.throttle(budget)
}

/// One member's dispatch slot.
#[repr(align(128))]
struct Slot {
    state: AtomicUsize,
    /// Bumped by the current leader per published section.
    gen: AtomicUsize,
    ptr: AtomicPtr<Section>,
    arg: AtomicUsize,
    /// Idle policy written by the releasing leader before `IDLE` is stored.
    idle_spin_ns: AtomicU64,
    idle_yield: AtomicBool,
    /// Spin budget, in polls, of this reserved member's waits for work (see
    /// `docs/design/waiting.md`); written by the leader at root-scope entry, and
    /// only when the value changes ([`Awake::set_spin_budget`]).
    spin_budget: AtomicU32,
    /// Set by the leader while the member's thread is lent to Rayon
    /// (`Exec::external` on a team token).
    lent: AtomicBool,
    /// Reservations of this member that ended, counted by the releasing leader
    /// before it stores `IDLE`. A new leader can claim the slot before the member
    /// has seen `IDLE`; the count tells the member, at the first section of the new
    /// reservation, that the placement it still has is the old one's.
    released: AtomicUsize,
    /// How many pieces of pool work this worker has unfinished on its stack
    /// ([`Awake::working`]); only that worker touches it.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    working: AtomicUsize,
    /// The mask this member saved before pinning itself; only the member thread
    /// of this slot touches it (see [`crate::pin::SavedMask`]).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    saved: crate::pin::SavedMask,
    /// Where this member sleeps once its spin and yields are spent; woken by
    /// the leader after it changed `gen`, `state`, `lent` or `wake_gen` of this
    /// slot.
    park: SlotParker,
    /// Advanced by a leader that opens a team scope while members sleep
    /// ([`Awake::pre_wake`]): the member wakes and spins, with nothing to run yet.
    wake_gen: WakeGen,
}

impl Slot {
    fn new() -> Self {
        Slot {
            state: AtomicUsize::new(ABSENT),
            gen: AtomicUsize::new(0),
            ptr: AtomicPtr::new(core::ptr::null_mut()),
            arg: AtomicUsize::new(0),
            idle_spin_ns: AtomicU64::new(0),
            idle_yield: AtomicBool::new(false),
            spin_budget: AtomicU32::new(crate::park::THROTTLED_POLLS),
            lent: AtomicBool::new(false),
            released: AtomicUsize::new(0),
            working: AtomicUsize::new(0),
            saved: crate::pin::SavedMask::new(),
            park: SlotParker::new(),
            wake_gen: WakeGen::new(),
        }
    }
}

/// The member slots of a pool, and beside their address (which every publish
/// reads) the words that keep a narrow section, and the opening of a team scope
/// with nobody asleep, from reading anything else.
#[repr(C)]
struct Slots {
    slots: Box<[Slot]>,
    /// The fewest dispatched targets any section of this pool's current row
    /// publishes in two levels (`usize::MAX`: none), from the built row or,
    /// once installed, the calibrated one. A pricing hint read with Relaxed
    /// ordering: the fan-out table stays the authority above it.
    two_level_from: AtomicUsize,
    /// Members of this pool asleep in their parkers: a hint for
    /// [`Awake::pre_wake`] (Relaxed), written only around a sleep.
    asleep: AtomicUsize,
}

impl core::ops::Deref for Slots {
    type Target = [Slot];
    fn deref(&self) -> &[Slot] {
        &self.slots
    }
}

/// The waiting state of one pool (`docs/design/waiting.md`).
///
/// On lines of its own: the member that finishes a section's last share
/// writes `sync` (its wake check), so no field a leader reads on every section
/// (the slots, the fan-out table) may share a line with it.
#[repr(align(128))]
pub(crate) struct Waits {
    /// Where leaders sleep in `join` and participants in `barrier`. One per
    /// pool: a member may wake it after its last decrement, when the section
    /// may already be gone, and the pool outlives every member loop.
    pub(crate) sync: Parker,
    /// Spin budget of a wait, in polls (`PoolBuilder::spin_polls`).
    pub(crate) spin_polls: u32,
    /// Diagnostics (`Pool::wait_counters`): sleeps of leaders in joins, of
    /// participants in barriers, and parks of members waiting for work.
    pub(crate) join_sleeps: AtomicU64,
    pub(crate) barrier_sleeps: AtomicU64,
    pub(crate) member_parks: AtomicU64,
}

/// Shared state of the awake members of one pool.
pub(crate) struct Awake {
    slots: Slots,
    /// What the joins and barriers of this pool's sections sleep on, and the
    /// pool's spin budget (`docs/design/waiting.md`).
    pub(crate) waits: Waits,
    pub(crate) shutdown: AtomicBool,
    /// Bumped by `Pool::release_idle`; members that started earlier leave when idle.
    pub(crate) release_epoch: AtomicUsize,
    pub(crate) defaults: WaitPolicy,
    /// The costs the pool was built with: the owner's
    /// (`PoolBuilder::dispatch_costs`) or the host default.
    costs: DispatchCosts,
    /// The owner installed `costs`; such a pool is never calibrated.
    explicit_costs: bool,
    /// The team row `Exec::calibrate_dispatch_costs` measured, set at most once,
    /// with the section fan-outs derived from it. One `OnceLock` publishes both
    /// at once: a reader sees the old row or the new one, never a mix, with one
    /// acquire load and no lock.
    calibrated_team: OnceLock<(WidthCosts, Box<[u16]>)>,
    /// `fanout[q]`: the fan-out of a team section of `q` participants priced
    /// from the built team row ([`WidthCosts::section_fanout`]), 0 for flat.
    fanout: Box<[u16]>,
    /// `groups[id]`: the counter of the group that member slot `id` heads in a
    /// two-level section. Apart from the slots so that a flat section touches
    /// exactly the slot lines it touched before two-level sections existed.
    groups: Box<[crate::park::Group]>,
    /// Whether a root scope pins its participants by default: the first
    /// `PoolBuilder::proc_bind` entry is not `ProcBind::Unpinned` (on by
    /// default). A region clause other than `Unpinned` pins regardless.
    pub(crate) pin: bool,
    /// How a region's placement is resolved, and the cache of resolved
    /// placements: what a root scope pins and what the domain map reports
    /// (`domain_map::Placer`).
    pub(crate) placer: crate::domain_map::Placer,
    /// Root scopes that placed nobody because a participant would have shared
    /// a CPU: the caller's set, or a place, had fewer CPUs than participants
    /// (`Pool::pin_skips`).
    pub(crate) pin_skips: AtomicU64,
    /// Workers in the state `OWED`, or about to enter it.
    owed: AtomicUsize,
    /// Broadcasts of plain tokens, and `Exec::external` calls, under way
    /// ([`Self::broadcasting`]).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    broadcasts: AtomicUsize,
    /// The CPU plus one of a placement whose end its member reports as refused; from
    /// then on `REFUSED_SLOT` plus the slot of that member, whose every attempt is
    /// refused until this is 0 (tests).
    #[cfg(test)]
    pub(crate) refuse_restore: AtomicUsize,
    /// The CPU plus one whose pin a member reports as refused (tests).
    #[cfg(test)]
    pub(crate) refuse_pin: AtomicUsize,
    /// Members look at nothing in their slot until the next section is published
    /// (tests): a release and a new claim then always come before the member has
    /// seen the end of its reservation.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) hold_members: AtomicBool,
    /// The next acquisition ends `hold_members` after its first look at `owed`, and
    /// goes on once a worker is `OWED` (tests): a restore that fails in between.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) owe_in_acquire: AtomicBool,
    /// Where the threads of a test that forces an interleaving are ([`Self::meet`]).
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) step: AtomicUsize,
    /// The NUMA node each slot's member was pinned onto by the last root scope
    /// that placed it, `pin::NO_NODE` when unknown. Written only when the team
    /// row has a multi-node term, read only to price a section (Relaxed: a
    /// pricing hint, not synchronization; a stale value only misprices).
    nodes: Box<[AtomicU16]>,
    /// Reads of `nodes`, so a test can check the default path makes none.
    #[cfg(test)]
    pub(crate) node_reads: AtomicU64,
    /// Stores into a member slot's `spin_budget`, so a test can check that a mint
    /// of an unchanged value makes none.
    #[cfg(all(test, feature = "parallel", target_os = "linux"))]
    pub(crate) spin_budget_writes: AtomicU64,
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) acquire_timeout: Duration,
    #[cfg(feature = "trace")]
    pub(crate) trace: crate::trace::Trace,
}

impl Awake {
    pub(crate) fn new(
        width: usize,
        defaults: WaitPolicy,
        acquire_timeout: Duration,
        costs: Option<DispatchCosts>,
        pin: bool,
        placer: crate::domain_map::Placer,
        spin_polls: u32,
    ) -> Self {
        let explicit_costs = costs.is_some();
        let costs = costs.unwrap_or_else(DispatchCosts::host_default);
        let fanout = fanouts(costs.team_row(), width);
        Awake {
            slots: Slots {
                slots: (0..width).map(|_| Slot::new()).collect(),
                two_level_from: AtomicUsize::new(two_level_from(&fanout)),
                asleep: AtomicUsize::new(0),
            },
            waits: Waits {
                sync: Parker::new(),
                spin_polls,
                join_sleeps: AtomicU64::new(0),
                barrier_sleeps: AtomicU64::new(0),
                member_parks: AtomicU64::new(0),
            },
            shutdown: AtomicBool::new(false),
            release_epoch: AtomicUsize::new(0),
            defaults,
            explicit_costs,
            fanout,
            groups: (0..width).map(|_| crate::park::Group::new()).collect(),
            costs,
            calibrated_team: OnceLock::new(),
            pin,
            placer,
            pin_skips: AtomicU64::new(0),
            owed: AtomicUsize::new(0),
            broadcasts: AtomicUsize::new(0),
            #[cfg(test)]
            refuse_restore: AtomicUsize::new(0),
            #[cfg(test)]
            refuse_pin: AtomicUsize::new(0),
            #[cfg(all(test, feature = "parallel"))]
            hold_members: AtomicBool::new(false),
            #[cfg(all(test, feature = "parallel"))]
            owe_in_acquire: AtomicBool::new(false),
            #[cfg(all(test, feature = "parallel"))]
            step: AtomicUsize::new(0),
            nodes: (0..width)
                .map(|_| AtomicU16::new(crate::pin::NO_NODE))
                .collect(),
            #[cfg(test)]
            node_reads: AtomicU64::new(0),
            #[cfg(all(test, feature = "parallel", target_os = "linux"))]
            spin_budget_writes: AtomicU64::new(0),
            acquire_timeout,
            #[cfg(feature = "trace")]
            trace: crate::trace::Trace::new(width),
        }
    }

    /// The team row this pool's team sections are priced from: the calibrated
    /// row once one is installed, else the built one. A decision reads it once.
    /// For pricing only; whether a multi-node term exists is
    /// [`multi_node`](Self::multi_node).
    #[inline]
    pub(crate) fn team_row(&self) -> &WidthCosts {
        self.calibrated_team
            .get()
            .map_or_else(|| self.costs.team_row(), |c| &c.0)
    }

    /// The fan-out of a section of `dispatched` targets, `slot_of` mapping a
    /// target position to its slot (0: flat).
    ///
    /// The team row prices the two shapes for hot members
    /// ([`WidthCosts::section_fanout`], tabled per width, one load and one
    /// index). Parked members change the comparison: each level then adds an OS
    /// wake latency, which the flat section pays once for all targets. So a
    /// section the row prices two-level stays flat when any of its group heads
    /// is parked, read from the head's own parker ([`SlotParker::parked_hint`],
    /// the read-modify-write the publish's wake makes on the same line anyway).
    /// A section below the row's first two-level width compares one word and
    /// reads nothing else.
    pub(crate) fn fanout(&self, dispatched: usize, slot_of: impl Fn(usize) -> usize) -> usize {
        #[cfg(feature = "test-hooks")]
        if let Some(f) = crate::test_hooks::fanout() {
            return if f < 2 || dispatched < 4 {
                0
            } else {
                f.min(dispatched / 2)
            };
        }
        // A section narrower than the first two-level width of the row reads
        // nothing else: this word sits with `slots`, which the publish reads.
        if dispatched < self.slots.two_level_from.load(Ordering::Relaxed) {
            return 0;
        }
        let table = self.calibrated_team.get().map_or(&self.fanout, |c| &c.1);
        let f = table.get(dispatched + 1).map_or(0, |&f| usize::from(f));
        let parked = (0..f).any(|k| {
            let head = slot_of(group(dispatched, f, k).start);
            self.slots[head].park.parked_hint()
        });
        if parked {
            0
        } else {
            f
        }
    }

    /// Whether the team row has a multi-node term, read from the built row: the
    /// calibrated row agrees (only a pool without owner costs is calibrated, no
    /// default row has a term and a calibrated row has none), so the dispatch
    /// paths that only need this flag never load the calibrated row.
    #[inline]
    pub(crate) fn multi_node(&self) -> bool {
        self.costs.team_row().has_multi_node()
    }

    /// The row of `kind` this pool prices from ([`team_row`](Self::team_row)
    /// for the team kind).
    #[inline]
    pub(crate) fn row(&self, kind: DispatchKind) -> &WidthCosts {
        match kind {
            DispatchKind::Team => self.team_row(),
            DispatchKind::InPool | DispatchKind::Outside => self.costs.row(kind),
        }
    }

    /// The effective costs (`Pool::dispatch_costs`): the built ones with the
    /// calibrated team row, if any.
    pub(crate) fn dispatch_costs(&self) -> DispatchCosts {
        self.costs.with(DispatchKind::Team, *self.team_row())
    }

    /// The default team row a calibration is checked against, or why this pool
    /// cannot be calibrated.
    pub(crate) fn calibration_base(&self) -> Result<&WidthCosts, CalibrationError> {
        if self.explicit_costs {
            return Err(CalibrationError::ExplicitCosts);
        }
        if self.calibrated_team.get().is_some() {
            return Err(CalibrationError::AlreadyCalibrated);
        }
        Ok(self.costs.team_row())
    }

    /// Installs a calibrated team row; `AlreadyCalibrated` if another call won.
    pub(crate) fn install_team_row(&self, row: WidthCosts) -> Result<(), CalibrationError> {
        let fanout = fanouts(&row, self.slots.len());
        let from = two_level_from(&fanout);
        self.calibrated_team
            .set((row, fanout))
            .map_err(|_| CalibrationError::AlreadyCalibrated)?;
        self.slots.two_level_from.store(from, Ordering::Relaxed);
        Ok(())
    }

    /// Records the node of each member's CPU in a placement: member `k >= 1`, on
    /// slot `ids[k - 1]`, is on `placement.get(k)`. `None` forgets them: the
    /// members are not on CPUs this crate chose.
    pub(crate) fn record_nodes(&self, ids: &[usize], placement: Option<crate::pin::Placement<'_>>) {
        for (k, &id) in ids.iter().enumerate() {
            let node = placement
                .and_then(|p| p.get(k + 1))
                .map_or(crate::pin::NO_NODE, crate::pin::node_of);
            if let Some(slot) = self.nodes.get(id) {
                slot.store(node, Ordering::Relaxed);
            }
        }
    }

    /// The node recorded for slot `id` ([`record_nodes`](Self::record_nodes)).
    pub(crate) fn node(&self, id: usize) -> u16 {
        #[cfg(test)]
        self.node_reads.fetch_add(1, Ordering::Relaxed);
        self.nodes
            .get(id)
            .map_or(crate::pin::NO_NODE, |n| n.load(Ordering::Relaxed))
    }

    /// The node count a team token led from node `lead()` with the members `ids`
    /// is priced at: 2 when their recorded nodes span two or more, else 1 (the
    /// multi-node term distinguishes nothing more). 1 without reading anything
    /// when the team row has no multi-node term, so the default costs one branch.
    pub(crate) fn team_nodes(&self, lead: impl FnOnce() -> u16, ids: &[usize]) -> NonZeroUsize {
        if !self.multi_node() {
            return NonZeroUsize::MIN;
        }
        let span = crate::pin::spans_nodes(
            core::iter::once(lead()).chain(ids.iter().map(|&id| self.node(id))),
        );
        if span {
            NonZeroUsize::MIN.saturating_add(1)
        } else {
            NonZeroUsize::MIN
        }
    }

    /// Workers currently running a member loop, reserved or idle.
    pub(crate) fn resident(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state.load(Ordering::Acquire) != ABSENT)
            .count()
    }

    /// Whether a worker is kept out because it is owed its mask.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn any_owed(&self) -> bool {
        self.owed.load(Ordering::SeqCst) != 0
    }

    /// The flag of a slot in `refuse_restore`: the top bit, which no CPU number and no
    /// slot reaches, on a target of any width.
    #[cfg(test)]
    const REFUSED_SLOT: usize = 1 << (usize::BITS - 1);

    /// Refuses every restore of the member in slot `id`, until `refuse_restore` is 0
    /// (tests).
    #[cfg(all(test, feature = "parallel", target_os = "linux"))]
    pub(crate) fn refuse_restore_of(&self, id: usize) {
        self.refuse_restore
            .store(Self::REFUSED_SLOT + id, Ordering::SeqCst);
    }

    /// Whether worker `id` is kept out because it is owed its mask (tests).
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn is_owed(&self, id: usize) -> bool {
        self.slots
            .get(id)
            .is_some_and(|s| s.state.load(Ordering::Acquire) == OWED)
    }

    /// Announces a broadcast of a plain token, or foreign code that may make one
    /// (`Exec::external`), until the guard drops: a worker that is owed its mask looks at
    /// its own queue meanwhile, or the broadcast would wait for it (`sched::broadcast`).
    #[cfg(feature = "parallel")]
    pub(crate) fn broadcasting(&self) -> impl Drop + '_ {
        struct Ended<'a>(&'a AtomicUsize);
        impl Drop for Ended<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.broadcasts.fetch_add(1, Ordering::SeqCst);
        Ended(&self.broadcasts)
    }

    /// Marks worker `id`, the calling thread, as having pool work on its stack until the
    /// guard drops. A worker that waits in a `rayon::join` of that work runs other jobs
    /// meanwhile, and takes no claim job ([`claim_job`]): the member loop would sit on top
    /// of the join, which could not return before the reservation ends, nor while the
    /// system refuses the worker its own mask.
    #[cfg(feature = "parallel")]
    pub(crate) fn working(&self, id: usize) -> impl Drop + '_ {
        struct Done<'a>(&'a AtomicUsize);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                self.0
                    .store(self.0.load(Ordering::Relaxed) - 1, Ordering::Relaxed);
            }
        }
        // One thread reads and writes it: no read-modify-write is needed.
        let n = &self.slots[id].working;
        n.store(n.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
        Done(n)
    }

    /// At step `at` of a test: goes to `next` and waits there for step `until`, or for 0,
    /// which ends the test's interleaving. Nothing happens at any other step.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn meet(&self, at: usize, next: usize, until: usize) {
        let (seq, step) = (Ordering::SeqCst, &self.step);
        if step.compare_exchange(at, next, seq, seq).is_ok() {
            while ![until, 0].contains(&step.load(seq)) {
                std::thread::yield_now();
            }
        }
    }

    /// Whether a worker outside `ids`, which the caller has just reserved, can serve
    /// Rayon: it is not `OWED`, nor about to be. A released member that has not come to
    /// its restore yet is waited for, for the acquisition timeout in all, and then counts
    /// as not free.
    ///
    /// A worker that another reservation holds counts as free, as it does when no
    /// restore is refused: two reservations can take all workers between them.
    fn leaves_a_worker(&self, ids: &[usize]) -> bool {
        let started = std::time::Instant::now();
        // From the end: the scan that claims starts at slot 0, so this finds the free
        // worker at once unless something is owed.
        self.slots.iter().enumerate().rev().any(|(i, s)| {
            if ids.contains(&i) {
                return false;
            }
            let mut nap = Nap::new(self.waits.spin_polls);
            loop {
                match s.state.load(Ordering::Acquire) {
                    OWED => return false,
                    // The member stores the result of its restore before it leaves
                    // `IDLE` for `OWED`, so this never reads "restored" before a refusal.
                    IDLE if s.saved.owes_mask() => {}
                    _ => return true,
                }
                if started.elapsed() >= self.acquire_timeout {
                    return false;
                }
                nap.poll();
            }
        })
    }

    /// Hands members back: they become idle under `policy`, or `OWED` when the
    /// system refused them their own mask in a section of this reservation.
    pub(crate) fn release(&self, ids: &[usize], policy: WaitPolicy) {
        let ns = u64::try_from(policy.idle_spin().as_nanos()).unwrap_or(u64::MAX);
        for &id in ids {
            let s = &self.slots[id];
            s.idle_spin_ns.store(ns, Ordering::Relaxed);
            s.idle_yield
                .store(policy.idle_runs_rayon(), Ordering::Relaxed);
            // Before `IDLE`: the claim that reads `IDLE`, and so every section it
            // publishes, comes after this count.
            s.released.fetch_add(1, Ordering::Relaxed);
            // The sections were joined, so the flag is what the member left. After an
            // acquisition that ran none, the member may be at the restore of its previous
            // reservation: it looks at the slot again after that (`member_loop`).
            let next = if s.saved.is_refused() {
                self.owed.fetch_add(1, Ordering::SeqCst);
                OWED
            } else {
                IDLE
            };
            #[cfg(all(test, feature = "parallel"))]
            self.meet(2, 3, 4);
            s.state.store(next, Ordering::SeqCst);
            #[cfg(all(test, feature = "parallel"))]
            self.meet(4, 5, 5);
            s.park.wake();
        }
    }

    /// Spin budget, in polls, of a wait in a root scope: the pool's budget, or
    /// the throttled one when the scope is oversubscribed.
    pub(crate) fn spin_budget(&self, over: bool) -> u32 {
        if over {
            crate::park::THROTTLED_POLLS.min(self.waits.spin_polls)
        } else {
            self.waits.spin_polls
        }
    }

    /// The spin budget a member slot currently has (tests).
    #[cfg(all(test, feature = "parallel", target_os = "linux"))]
    pub(crate) fn slot_spin_budget(&self, id: usize) -> u32 {
        self.slots[id].spin_budget.load(Ordering::Relaxed)
    }

    /// Stores into member slots' `spin_budget` so far (tests); a mint of an
    /// unchanged value makes none.
    #[cfg(all(test, feature = "parallel", target_os = "linux"))]
    pub(crate) fn spin_budget_writes(&self) -> u64 {
        self.spin_budget_writes.load(Ordering::Relaxed)
    }

    /// Sets the spin budget of the given reserved members' waits for work.
    ///
    /// A root team scope writes it once at entry ([`Self::spin_budget`] of
    /// whether it is oversubscribed). Nothing else changes it, so a member keeps the value of the
    /// scope it was reserved for.
    pub(crate) fn set_spin_budget(&self, ids: &[usize], polls: u32) {
        crate::probe::hit(crate::probe::Probe::SpinBudget);
        for &id in ids {
            let slot = &self.slots[id];
            // The slot's line also carries `gen`, which a waiting member polls, so
            // an unchanged store would invalidate one line per member per mint
            // (threadteam-rs#67).
            if slot.spin_budget.load(Ordering::Relaxed) == polls {
                continue;
            }
            slot.spin_budget.store(polls, Ordering::Relaxed);
            #[cfg(all(test, feature = "parallel", target_os = "linux"))]
            self.spin_budget_writes.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Pins member slot `id` onto `cpu`, on the calling thread, and checks the
    /// result ([`crate::pin::SavedMask::pin`]).
    ///
    /// Only the worker whose index is `id` may call this and the three functions
    /// below: it owns the slot's saved mask (see [`crate::pin::SavedMask`]).
    pub(crate) fn pin_member(&self, id: usize, cpu: usize) -> bool {
        #[cfg(test)]
        if self.refuse_pin.load(Ordering::Relaxed) == cpu + 1 {
            return false;
        }
        // A member that still has the mask of an earlier placement has nothing to
        // be pinned from until it gets its own back.
        self.slots.get(id).is_some_and(|slot| {
            (!slot.saved.is_refused() || self.unpin_member(id)) && slot.saved.pin(cpu)
        })
    }

    /// Gives member `id` its own mask for work that is not its team's
    /// (`Exec::external` called by a pinned participant, for example the member
    /// that leads a `fork` child). Whether it was pinned: then
    /// [`resume_member`](Self::resume_member) has to follow.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn lend_member(&self, id: usize) -> bool {
        self.slots.get(id).is_some_and(|slot| slot.saved.lend())
    }

    /// Puts member `id` back on the CPU its team gave it.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    ///
    /// `false` when the system refused: the member stays away
    /// ([`crate::pin::SavedMask::is_away`]), and a section it is given before a
    /// later attempt succeeds fails instead of running its share elsewhere.
    pub(crate) fn resume_member(&self, id: usize) -> bool {
        let Some(slot) = self.slots.get(id) else {
            return true;
        };
        #[cfg(test)]
        if slot.saved.is_away() && self.refuse_pin.load(Ordering::Relaxed) == slot.saved.place() {
            return false;
        }
        slot.saved.resume()
    }

    /// Puts member `id`, which ran foreign work inside its share, back on its CPU.
    /// `false` when the system refused: the share has strayed and fails, whatever it
    /// does with the panic that reports it (`Section::execute_member`).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn rebind_in_share(&self, id: usize) -> bool {
        let back = self.resume_member(id);
        if let Some(slot) = self.slots.get(id).filter(|_| !back) {
            slot.saved.stray();
        }
        back
    }

    /// Whether member `id` is inside a share that strayed from its CPU.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn has_strayed(&self, id: usize) -> bool {
        self.slots.get(id).is_some_and(|s| s.saved.has_strayed())
    }

    /// Whether one of these reserved members has a mask that is not its own because
    /// the system refused to restore it. Asked after a section that joined them.
    pub(crate) fn any_refused(&self, ids: &[usize]) -> bool {
        ids.iter().any(|&id| self.slots[id].saved.is_refused())
    }

    /// Whether no worker is kept out of Rayon because it is owed its own mask, for
    /// an entry that needs all of them. A released member that has not come to its
    /// restore yet is waited for: it is awake and about to do it.
    pub(crate) fn all_have_their_masks(&self) -> bool {
        for s in &*self.slots {
            let mut nap = Nap::new(self.waits.spin_polls);
            while s.state.load(Ordering::Acquire) == IDLE && s.saved.owes_mask() {
                nap.poll();
            }
        }
        !self.any_owed()
    }

    /// The members that are still owed their own mask (tests). Meaningful after a
    /// join with them.
    #[cfg(all(test, feature = "parallel", target_os = "linux"))]
    pub(crate) fn owed_masks(&self) -> usize {
        self.slots.iter().filter(|s| s.saved.owes_mask()).count()
    }

    /// Restores the saved mask of member `id` and forgets its place. `false` when
    /// the system refused ([`crate::pin::SavedMask::restore`]).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn unpin_member(&self, id: usize) -> bool {
        let Some(slot) = self.slots.get(id) else {
            return true;
        };
        #[cfg(test)]
        {
            let refuse = &self.refuse_restore;
            let (place, this) = (slot.saved.place(), Self::REFUSED_SLOT + id);
            if place != 0 {
                let _ = refuse.compare_exchange(place, this, Ordering::SeqCst, Ordering::SeqCst);
            }
            if refuse.load(Ordering::SeqCst) == this && slot.saved.owes_mask() {
                return slot.saved.restore_refused();
            }
        }
        slot.saved.restore()
    }

    /// Keeps every section of this pool flat until the guard drops, then
    /// restores the first two-level width of the row in force: a calibration
    /// measures flat sections, so the row it installs prices the flat shape the
    /// two-level decision compares against (`Exec::calibrate_dispatch_costs`).
    /// No section reads anything more: it is the word a narrow section compares.
    pub(crate) fn flat_while_calibrating(&self) -> impl Drop + '_ {
        struct Restore<'a>(&'a Awake);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                let aw = self.0;
                let table = aw.calibrated_team.get().map_or(&aw.fanout, |c| &c.1);
                aw.slots
                    .two_level_from
                    .store(two_level_from(table), Ordering::Relaxed);
            }
        }
        self.slots
            .two_level_from
            .store(usize::MAX, Ordering::Relaxed);
        Restore(self)
    }

    /// Members whose parker has a sleeper now (test hook).
    #[cfg(feature = "test-hooks")]
    pub(crate) fn parked_members(&self) -> usize {
        self.slots.iter().filter(|s| s.park.parked_hint()).count()
    }

    /// Number of member slots (tests).
    #[cfg(test)]
    pub(crate) fn len_slots(&self) -> usize {
        self.slots.len()
    }

    /// The first two-level width in force and the fan-out the table gives a
    /// section of `participants` (tests).
    #[cfg(test)]
    pub(crate) fn shape_state(&self, participants: usize) -> (usize, usize) {
        let table = self.calibrated_team.get().map_or(&self.fanout, |c| &c.1);
        (
            self.slots.two_level_from.load(Ordering::Relaxed),
            table.get(participants).map_or(0, |&f| usize::from(f)),
        )
    }

    /// Wakes every parked member (see [`SlotParker`]); a test hook, the entries wake
    /// only the slots they changed.
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    pub(crate) fn wake_parked(&self) {
        for s in &*self.slots {
            s.park.wake();
        }
    }

    /// Wakes the reserved members `ids` if one of them sleeps, and returns without
    /// waiting for them: the opening of a team scope. Each starts a new wait
    /// episode, so the wake-ups overlap the leader's work before its first
    /// sections instead of adding up, one section after another, in the sections
    /// that first use each member (threadteam-rs#154).
    ///
    /// No section is published, nobody is joined, and no lock is taken
    /// ([`SlotParker::wake`]): a member that is descheduled on its way to sleep does
    /// not hold up the leader. With no member of the pool asleep it is one relaxed load. When others sleep but none of `ids`, it reads
    /// their parkers and writes nothing, so a narrow scope beside sleeping members
    /// does not disturb its own spinning ones. A member that goes to sleep right
    /// after these reads is woken by its next section, as without a pre-wake.
    pub(crate) fn pre_wake(&self, ids: &[usize]) {
        if self.slots.asleep.load(Ordering::Relaxed) == 0
            || !ids.iter().any(|&id| self.slots[id].park.parked_hint())
        {
            return;
        }
        // All of them: the others are likely at the end of their spin.
        for &id in ids {
            let s = &self.slots[id];
            s.wake_gen.advance(&s.park);
        }
    }

    /// Pre-wakes of member slot `id` so far (tests).
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn pre_wakes(&self, id: usize) -> usize {
        self.slots[id].wake_gen.current()
    }

    /// Whether the member of slot `id` is in its parker now (tests).
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn is_parked(&self, id: usize) -> bool {
        self.slots[id].park.parked_hint()
    }

    /// Publishes `section` to its targets (position `p` gets argument `p + 1`).
    ///
    /// The caller leads every target (its slot is `RESERVED` for the caller)
    /// and keeps `section` alive until its completion counter reaches zero.
    /// Each published target's generation is bumped and its own parker woken
    /// (one atomic read-modify-write on its slot when it does not sleep). A flat
    /// section is published to every target here; a two-level one
    /// (`Section::fanout`) only to its group heads, which publish it to the
    /// rest of their groups ([`publish_group`](Self::publish_group)). Members
    /// the section does not address are not touched.
    /// Sections published to any slot so far (tests: "no extra dispatch").
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn generations(&self) -> usize {
        self.slots
            .iter()
            .map(|s| s.gen.load(Ordering::SeqCst))
            .sum()
    }

    pub(crate) fn publish(&self, section: &Section) {
        if section.fanout == 0 {
            self.publish_to(section, 0..section.dispatched);
        } else {
            self.publish_to(
                section,
                (0..section.fanout).map(|k| group(section.dispatched, section.fanout, k).start),
            );
        }
        trace!(self, None, Publish);
    }

    /// The head of the group at positions `group` arms the group's counter
    /// (on its slot `head`) and publishes `section` to the rest of the group.
    fn publish_group(&self, section: &Section, head: usize, group: core::ops::Range<usize>) {
        #[cfg(feature = "test-hooks")]
        crate::test_hooks::count_group_publish();
        self.groups[head].arm(group.len());
        self.publish_to(section, group.start + 1..group.end);
    }

    fn publish_to(&self, section: &Section, positions: impl Iterator<Item = usize> + Clone) {
        let ptr = (section as *const Section).cast_mut();
        for pos in positions.clone() {
            let s = &self.slots[section.slot(pos)];
            s.arg.store(pos + 1, Ordering::Relaxed);
            s.ptr.store(ptr, Ordering::Relaxed);
            // fetch_add: always the latest value, whichever thread led before.
            s.gen.fetch_add(1, Ordering::SeqCst);
        }
        // Wake after every generation is bumped, so that a spinning member
        // starts without waiting for the wake checks of the slots after it.
        for pos in positions {
            self.slots[section.slot(pos)].park.wake();
        }
    }

    /// Lends (or takes back) the members' threads to Rayon: while lent, a
    /// reserved member runs the pool's jobs instead of idling.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn lend(&self, ids: &[usize], on: bool) {
        for &id in ids {
            let s = &self.slots[id];
            s.lent.store(on, Ordering::SeqCst);
            if on {
                s.park.wake();
            }
        }
    }

    /// Reserves `need` members, or refuses without waiting for a Rayon job.
    ///
    /// Idle resident members are claimed with a compare-and-swap. Missing ones
    /// are requested with claim jobs; the leader waits at most the pool's
    /// acquisition timeout for *idle workers to wake up*, never for a worker
    /// that is busy: when the members are not all there by then the claim is
    /// closed, every tentative member is released and `Unavailable` returned.
    ///
    /// Workers in the state `OWED` count as taken, and one worker stays free beside
    /// them and this reservation, as it does without them: the entries of plain
    /// tokens need one. That is checked again once the members are reserved, because a
    /// released member can fail its restore meanwhile ([`Self::leaves_a_worker`]).
    pub(crate) fn acquire(
        self: &std::sync::Arc<Self>,
        pool: &crate::pool::Pool,
        need: usize,
        policy: WaitPolicy,
        spin_budget: u32,
    ) -> Result<Reservation, Refused> {
        let owed = self.owed.load(Ordering::SeqCst);
        if need > 0 && owed > 0 && need + owed >= self.slots.len() {
            return Err(Refused::Unavailable);
        }
        #[cfg(all(test, feature = "parallel"))]
        if self.owe_in_acquire.swap(false, Ordering::SeqCst) {
            self.hold_members.store(false, Ordering::SeqCst);
            while !(0..self.slots.len()).any(|id| self.is_owed(id)) {
                std::thread::yield_now();
            }
        }
        let mut ids = Vec::with_capacity(need);
        // Idle members are claimed with a compare-and-swap. A member that is
        // inside `yield_now` is not claimable at that instant, but it is only
        // polling unless it found a job; retry for at most the timeout while
        // such members exist, instead of treating them as busy at once.
        let started = std::time::Instant::now();
        let mut nap = Nap::new(self.waits.spin_polls);
        loop {
            let mut yielding = false;
            for (i, s) in self.slots.iter().enumerate() {
                if ids.len() == need {
                    break;
                }
                match s
                    .state
                    .compare_exchange(IDLE, RESERVED, Ordering::AcqRel, Ordering::Relaxed)
                {
                    Ok(_) => ids.push(i),
                    Err(YIELD) => yielding = true,
                    Err(_) => {}
                }
            }
            if ids.len() == need || !yielding || started.elapsed() >= self.acquire_timeout {
                break;
            }
            nap.poll();
        }
        let missing = need - ids.len();
        if missing > 0 {
            self.claim_cold(pool, missing, &mut ids);
            if ids.len() < need {
                self.release(&ids, policy);
                return Err(Refused::Unavailable);
            }
        }
        if need > 0 && !self.leaves_a_worker(&ids) {
            self.release(&ids, policy);
            return Err(Refused::Unavailable);
        }
        self.set_spin_budget(&ids, spin_budget);
        enlist(ids.len() + 1);
        Ok(Reservation {
            awake: std::sync::Arc::clone(self),
            ids,
            policy,
        })
    }

    #[cfg(feature = "parallel")]
    fn claim_cold(
        self: &std::sync::Arc<Self>,
        pool: &crate::pool::Pool,
        missing: usize,
        ids: &mut Vec<usize>,
    ) {
        use std::sync::Arc;
        use std::time::Instant;
        let acq = Arc::new(Acq::new(missing));
        for _ in 0..missing {
            let (aw, a) = (Arc::clone(self), Arc::clone(&acq));
            pool.inner().spawn(move || claim_job(&aw, &a));
        }
        // Elapsed time, not a deadline: `Instant + Duration` overflows for a huge timeout,
        // and a panic here would leave the members reserved.
        let started = Instant::now();
        let mut nap = Nap::new(self.waits.spin_polls);
        while acq.joined() < missing && started.elapsed() < self.acquire_timeout {
            nap.poll();
        }
        let n = acq.close();
        for slot in acq.ids.iter().take(n) {
            let mut nap = Nap::new(self.waits.spin_polls);
            loop {
                let id = slot.load(Ordering::Acquire);
                if id != usize::MAX {
                    ids.push(id);
                    break;
                }
                nap.poll();
            }
        }
    }

    #[cfg(not(feature = "parallel"))]
    fn claim_cold(
        self: &std::sync::Arc<Self>,
        _pool: &crate::pool::Pool,
        _missing: usize,
        _ids: &mut Vec<usize>,
    ) {
    }
}

/// Members reserved for one leader; released on drop, also on unwind.
pub(crate) struct Reservation {
    awake: std::sync::Arc<Awake>,
    pub(crate) ids: Vec<usize>,
    policy: WaitPolicy,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        // Every section was joined before its entry returned, so nothing is
        // outstanding here. Delist first: the released members start their
        // idle episodes without this reservation's own pressure.
        delist(self.ids.len() + 1);
        self.awake.release(&self.ids, self.policy);
    }
}

/// One acquisition: how many claim jobs found a worker, and which.
#[cfg(feature = "parallel")]
struct Acq {
    joined: AtomicUsize,
    ids: Vec<AtomicUsize>,
}

#[cfg(feature = "parallel")]
impl Acq {
    const CLOSED: usize = 1 << (usize::BITS - 1);

    fn new(capacity: usize) -> Self {
        Acq {
            joined: AtomicUsize::new(0),
            ids: (0..capacity)
                .map(|_| AtomicUsize::new(usize::MAX))
                .collect(),
        }
    }

    fn joined(&self) -> usize {
        self.joined.load(Ordering::Acquire) & !Self::CLOSED
    }

    /// A claim job asks for a position; `None` when closed or full.
    fn join(&self) -> Option<usize> {
        let mut cur = self.joined.load(Ordering::Acquire);
        loop {
            if cur & Self::CLOSED != 0 || cur >= self.ids.len() {
                return None;
            }
            match self.joined.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(cur),
                Err(now) => cur = now,
            }
        }
    }

    /// Closes the claim; later jobs do nothing. Returns the joined count.
    fn close(&self) -> usize {
        self.joined.fetch_or(Self::CLOSED, Ordering::AcqRel) & !Self::CLOSED
    }
}

/// Runs on a pool worker: becomes a member for the acquisition, or does nothing.
#[cfg(feature = "parallel")]
fn claim_job(aw: &std::sync::Arc<Awake>, acq: &std::sync::Arc<Acq>) {
    let Some(w) = rayon::current_thread_index() else {
        return;
    };
    let Some(slot) = aw.slots.get(w) else {
        return;
    };
    if slot.working.load(Ordering::Relaxed) > 0
        || slot
            .state
            .compare_exchange(ABSENT, RESERVED, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
    {
        // Taken by a worker that waits inside other work of the pool
        // ([`Awake::working`]), or by a resident member that is serving Rayon
        // (idle_runs_rayon): its thread cannot host a second loop. Hand the job back to
        // the pool unless the acquisition is already over.
        if acq.joined.load(Ordering::Acquire) & Acq::CLOSED == 0 {
            let (aw, acq) = (std::sync::Arc::clone(aw), std::sync::Arc::clone(acq));
            rayon::spawn(move || claim_job(&aw, &acq));
        }
        return;
    }
    let seen = slot.gen.load(Ordering::Acquire);
    let epoch = aw.release_epoch.load(Ordering::Relaxed);
    match acq.join() {
        Some(pos) => {
            acq.ids[pos].store(w, Ordering::Release);
            member_loop(aw, w, seen, epoch);
        }
        None => slot.state.store(ABSENT, Ordering::Release),
    }
}

/// The member loop. Returns when the idle policy, `release_idle` or shutdown
/// returns the thread to Rayon.
///
/// A reserved member waits for work in episodes (`docs/design/waiting.md`): an
/// episode starts when it first finds nothing to do after its last share (or
/// after it started, or was taken back from Rayon), spins for the slot's spin
/// budget in polls, yields a few times, then parks and stays reserved. The
/// budget is a count, so a member that is descheduled does not spend it while
/// it waits for its CPU.
///
/// An unreserved (`IDLE`) member returns to Rayon after the policy's
/// `idle_spin` of wall time or after an episode of the pool's spin budget and
/// the yields, whichever comes first, so a team released between calls does
/// not keep every CPU busy for the whole `idle_spin`. Every episode's budget is
/// throttled while the process is oversubscribed ([`throttle`]).
#[cfg(feature = "parallel")]
fn member_loop(aw: &Awake, id: usize, mut seen: usize, epoch: usize) {
    use crate::park::{Step, Waiter};
    use std::time::Instant;
    let slot = &aw.slots[id];
    // An `IDLE` episode: when it began, and its staged wait (spin, yields, then
    // the member leaves for Rayon instead of sleeping).
    let mut idle_since: Option<(Instant, Waiter)> = None;
    let mut waiter: Option<Waiter> = None;
    // The slot's pre-wake generation when that episode began.
    let mut wake_seen = 0;
    // A wait in a state the loop is leaving (no waker: it naps).
    let mut transient: Option<Nap> = None;
    let mut was_lent = false;
    let mut reserved = true;
    // The sleep before the next attempt in the state `OWED`.
    let mut retry = NAP;
    // The reservations of this slot whose end the member acted on. No section has
    // run in this loop yet, so there is no placement an earlier end could leave.
    let mut released = slot.released.load(Ordering::Relaxed);
    trace!(aw, Some(id), Enter);
    loop {
        #[cfg(test)]
        while aw.hold_members.load(Ordering::SeqCst) && slot.gen.load(Ordering::SeqCst) == seen {
            std::thread::yield_now();
        }
        let state = slot.state.load(Ordering::Acquire);
        // Pinning ends with the reservation, and it ends on this thread: a
        // member restores its own mask before it leaves `RESERVED` and before
        // it serves Rayon work (a lend restores it below).
        if state == RESERVED {
            reserved = true;
        } else if reserved {
            reserved = false;
            #[cfg(test)]
            if state == IDLE {
                aw.meet(1, 2, 3);
            }
            if !aw.unpin_member(id) && state == IDLE {
                // Out of reach of a new leader until the mask is back. One that was
                // faster finds out in its first section, before it runs anything.
                aw.owed.fetch_add(1, Ordering::SeqCst);
                if slot
                    .state
                    .compare_exchange(IDLE, OWED, Ordering::AcqRel, Ordering::Relaxed)
                    .is_err()
                {
                    aw.owed.fetch_sub(1, Ordering::SeqCst);
                    // Claimed meanwhile, and perhaps released again without a section, by
                    // a leader that did not see the refusal: the slot would be `IDLE` with
                    // the mask still owed. So the next look counts as the end of a
                    // reservation whatever it finds.
                    reserved = true;
                    #[cfg(test)]
                    aw.meet(3, 4, 5);
                }
                continue;
            }
        }
        if !matches!(state, RESERVED | IDLE | OWED) {
            idle_since = None;
            waiter = None;
            transient
                .get_or_insert_with(|| Nap::new(aw.waits.spin_polls))
                .poll();
            continue;
        }
        transient = None;
        match state {
            RESERVED if slot.lent.load(Ordering::Acquire) => {
                if !was_lent {
                    was_lent = true;
                    // The thread serves the pool's jobs now: undo our pin first. When
                    // the system refuses that, it serves them on its one CPU: without
                    // it a `rayon::broadcast` in the callback would never return.
                    slot.saved.lend();
                    trace!(aw, Some(id), LentBegin);
                }
                idle_since = None;
                waiter = None;
                // Serve the pool's jobs; resume team service when taken back.
                if !matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
                    for _ in 0..32 {
                        std::hint::spin_loop();
                    }
                }
            }
            RESERVED => {
                if was_lent {
                    was_lent = false;
                    // Back on its own CPU before it waits for, or runs, a
                    // section of its team (threadteam-rs#154).
                    // A refusal is retried, and reported, at its next section.
                    let _ = aw.resume_member(id);
                    trace!(aw, Some(id), LentEnd);
                }
                idle_since = None;
                let g = slot.gen.load(Ordering::Acquire);
                if g == seen {
                    let w = waiter.get_or_insert_with(|| {
                        wake_seen = slot.wake_gen.current();
                        Waiter::new(throttle(slot.spin_budget.load(Ordering::Relaxed)))
                    });
                    if w.step() == Step::Sleep {
                        aw.waits.member_parks.fetch_add(1, Ordering::Relaxed);
                        trace!(aw, Some(id), ParkEnter);
                        aw.slots.asleep.fetch_add(1, Ordering::Relaxed);
                        park_member(slot, seen, wake_seen);
                        aw.slots.asleep.fetch_sub(1, Ordering::Relaxed);
                        trace!(aw, Some(id), ParkExit);
                        waiter = None;
                    }
                } else {
                    seen = g;
                    waiter = None;
                    // The first section of a new reservation: a placement that is
                    // left belongs to the previous one, whose end this member may
                    // not have seen (claimed again at once). It goes before the
                    // check below could retry it. `gen` was read with Acquire, so
                    // the count is at least that of the claim behind this section.
                    let ended = slot.released.load(Ordering::Relaxed);
                    if ended != released {
                        released = ended;
                        // A refusal is kept in the slot: the opening section tries
                        // again, and the scope is refused if that fails too.
                        let _ = aw.unpin_member(id);
                    }
                    let ptr = slot.ptr.load(Ordering::Relaxed);
                    let arg = slot.arg.load(Ordering::Relaxed);
                    // SAFETY: the leader keeps the section alive until its
                    // completion counter reaches zero, which happens only
                    // after the call below decremented it.
                    trace!(aw, Some(id), SectionBegin);
                    // SAFETY: as above; `aw` outlives this loop, so the wake
                    // after the last decrement does not touch the section.
                    // A member that could not return to its CPU fails its share.
                    let bound = !slot.saved.is_away() || aw.resume_member(id);
                    unsafe { Section::execute_member(aw, id, ptr, arg, bound) };
                    trace!(aw, Some(id), SectionEnd);
                }
            }
            OWED => {
                // Only this thread leaves the state, so nobody claims it meanwhile.
                idle_since = None;
                waiter = None;
                if aw.unpin_member(id) {
                    retry = NAP;
                    slot.state.store(IDLE, Ordering::SeqCst);
                    aw.owed.fetch_sub(1, Ordering::SeqCst);
                } else if aw.shutdown.load(Ordering::Acquire) {
                    // The pool ends, and its threads with it: `owed` stays, which
                    // keeps them out of the cache (`Pool`'s drop).
                    slot.state.store(ABSENT, Ordering::Release);
                    trace!(aw, Some(id), Leave);
                    return;
                } else if aw.broadcasts.load(Ordering::SeqCst) > 0
                    && matches!(rayon::yield_local(), Some(rayon::Yield::Executed))
                {
                    // Ran its share of a broadcast that was queued before this state
                    // (`sched::broadcast`) or made inside `Exec::external`, or another job
                    // of this worker's own queue, on the mask it has. Look again at once:
                    // there may be more.
                } else {
                    std::thread::sleep(retry);
                    retry = (retry * 2).min(NAP * 64);
                }
            }
            _ => {
                // IDLE: claimable, until the episode's staged wait is spent,
                // `idle_spin` of wall time elapsed, the pool released its idle
                // members or shut down; then the thread returns to Rayon, whose
                // idle worker sleeps.
                waiter = None;
                let (since, w) = idle_since.get_or_insert_with(|| {
                    (Instant::now(), Waiter::new(throttle(aw.waits.spin_polls)))
                });
                let spin_ns = slot.idle_spin_ns.load(Ordering::Relaxed);
                let leave = aw.shutdown.load(Ordering::Relaxed)
                    || aw.release_epoch.load(Ordering::Relaxed) != epoch
                    || w.slept()
                    || since.elapsed().as_nanos() >= u128::from(spin_ns);
                if leave {
                    if slot
                        .state
                        .compare_exchange(IDLE, ABSENT, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                    {
                        trace!(aw, Some(id), Leave);
                        return;
                    }
                    continue; // claimed meanwhile
                }
                if slot.idle_yield.load(Ordering::Relaxed)
                    && slot
                        .state
                        .compare_exchange(IDLE, YIELD, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok()
                {
                    let ran = rayon::yield_now();
                    slot.state.store(IDLE, Ordering::Release);
                    if !matches!(ran, Some(rayon::Yield::Executed)) {
                        // Nothing to run: stay claimable for a moment.
                        for _ in 0..64 {
                            std::hint::spin_loop();
                        }
                    }
                }
                // One poll of the episode; its sleep phase is the exit above.
                let _ = w.step();
            }
        }
    }
}

/// Sleeps (still reserved) until a section is published, the reservation ends,
/// the thread is lent, or a leader pre-woke the slot since the wait episode began
/// (`wake_seen`). The handshake lives in [`SlotParker`].
#[cfg(feature = "parallel")]
fn park_member(slot: &Slot, seen: usize, wake_seen: usize) {
    slot.park.park_while(|| {
        slot.gen.load(Ordering::SeqCst) == seen
            && slot.state.load(Ordering::SeqCst) == RESERVED
            && !slot.lent.load(Ordering::SeqCst)
            && slot.wake_gen.current() == wake_seen
    });
}

/// A unit of dispatched work, living on the leader's stack.
pub(crate) struct Section {
    call: unsafe fn(*const (), &Section, usize),
    data: *const (),
    size: usize,
    /// Number of dispatched targets and the map from target position to slot.
    dispatched: usize,
    slot_of: unsafe fn(*const (), usize) -> usize,
    slot_data: *const (),
    /// The root scope this section belongs to has more participants than the
    /// caller's CPU set has CPUs. Nested sections of the same root inherit it;
    /// it is never recomputed from a child's size.
    pub(crate) over: bool,
    /// Number of groups of a two-level publish and join, 0 for flat
    /// ([`Awake::fanout`]).
    fanout: usize,
    /// Dispatched participants (flat) or groups (two-level) that have not
    /// finished.
    done: crate::park::Completion,
    barrier: crate::park::Barrier,
    cancelled: crate::sync::AtomicBool,
    /// The pool's waiting state; null when the section has no pool (nothing is
    /// dispatched, and its single participant never waits).
    waits: *const Waits,
    /// First panic payload, boxed twice so that it fits an `AtomicPtr`.
    /// (A `Mutex` would allocate on first use on some platforms.)
    panic: AtomicPtr<Box<dyn Any + Send>>,
}

// SAFETY: `data` points to a `Sync` closure that outlives the section; `waits`
// points to the pool's `Waits` (in `Awake`, which outlives every section and
// member loop) and is only read; every other field is an atomic, a plain flag
// written before the section is published (and read only after a member
// observed the publishing `gen` with acquire ordering), or a function pointer.
unsafe impl Sync for Section {}

/// The geometry of a section: its shares, its participants, and the flags of
/// the root scope it belongs to.
#[derive(Clone, Copy)]
pub(crate) struct Geometry {
    /// Number of dispatched targets (participants minus the leader).
    pub(crate) dispatched: usize,
    /// Number of participants, leader included.
    pub(crate) size: usize,
    /// The root scope is oversubscribed.
    pub(crate) over: bool,
}

impl Section {
    pub(crate) fn new(
        call: unsafe fn(*const (), &Section, usize),
        data: *const (),
        slot_of: unsafe fn(*const (), usize) -> usize,
        slot_data: *const (),
        geometry: Geometry,
        waits: Option<&Waits>,
        fanout: usize,
    ) -> Self {
        let Geometry {
            dispatched,
            size,
            over,
        } = geometry;
        Section {
            call,
            data,
            size,
            dispatched,
            slot_of,
            slot_data,
            over,
            fanout,
            done: crate::park::Completion::new(if fanout == 0 { dispatched } else { fanout }),
            barrier: crate::park::Barrier::new(size),
            cancelled: crate::sync::AtomicBool::new(false),
            waits: waits.map_or(core::ptr::null(), |w| w as *const Waits),
            panic: AtomicPtr::new(core::ptr::null_mut()),
        }
    }

    /// Slot of the target at `pos`.
    fn slot(&self, pos: usize) -> usize {
        // SAFETY: `slot_of` and `slot_data` were paired by the creator.
        unsafe { (self.slot_of)(self.slot_data, pos) }
    }

    /// Calls the section's function on the leader thread.
    ///
    /// # Safety
    ///
    /// `call` and `data` were built together by the creator of the section.
    pub(crate) unsafe fn call_here(&self, arg: usize) {
        (self.call)(self.data, self, arg);
    }

    /// Runs a dispatched share on a member thread and signals completion: to
    /// the section's counter when it is flat, else to the counter of the
    /// member's group, after publishing the section to the rest of the group
    /// when the member is its head.
    ///
    /// With `bound` false the member is not on the CPU of its placement and the
    /// system refused to put it back: its share is not run, it fails with a panic,
    /// which the leader re-raises like any participant's. A share that strayed fails
    /// the same way at its end: inside it the member (slot `id`) ran foreign work and
    /// could not return to its CPU, and the share may have caught the panic.
    ///
    /// # Safety
    ///
    /// `ptr` is the section published for this member; it stays alive until
    /// its completion counter reaches zero, which needs this share's finish
    /// (and, for a head, its whole group's). It is not used after that finish.
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    unsafe fn execute_member(aw: &Awake, id: usize, ptr: *const Section, arg: usize, bound: bool) {
        // The pool's waiting state outlives the section: read it now, use it
        // after the decrement that may let the leader free the section.
        let waits = (*ptr).waits;
        let head = {
            let sec = &*ptr;
            let head = (sec.fanout != 0).then(|| {
                let pos = arg - 1;
                let group = group_at(sec.dispatched, sec.fanout, pos);
                let head = sec.slot(group.start);
                if pos == group.start {
                    aw.publish_group(sec, head, group);
                }
                head
            });
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                assert!(bound, "{}", crate::pin::REBIND_REFUSED);
                sec.call_here(arg);
            }));
            if let Err(p) = r {
                sec.fail(p);
            }
            if aw.slots[id].saved.take_strayed() {
                sec.fail_strayed();
            }
            head
        };
        let root = core::ptr::addr_of!((*ptr).done);
        let sync = waits.as_ref().map(|w| &w.sync);
        match head {
            // The group counter lives in `aw`, which outlives the section.
            Some(head) => aw.groups[head].finish(root, sync),
            None => crate::park::Completion::finish(root, sync),
        }
    }

    /// The pool's waiting state, if the section has a pool.
    fn waits(&self) -> Option<&Waits> {
        // SAFETY: `waits` is null or points into the pool's `Awake`, which
        // outlives the section.
        unsafe { self.waits.as_ref() }
    }

    /// A wait episode of this section's join or barrier.
    fn waiter(&self) -> crate::park::Waiter {
        match self.waits() {
            Some(w) => crate::park::Waiter::new(if self.over {
                crate::park::THROTTLED_POLLS.min(w.spin_polls)
            } else {
                throttle(w.spin_polls)
            }),
            None => crate::park::Waiter::new(u32::MAX),
        }
    }

    /// Fails a share that strayed, like the panic it may have caught; a panic the
    /// share itself ended with stays the one that is re-raised.
    #[cold]
    fn fail_strayed(&self) {
        self.fail(Box::new(crate::pin::REBIND_REFUSED.to_string()));
    }

    /// Records a participant's panic and cancels barriers.
    pub(crate) fn fail(&self, payload: Box<dyn Any + Send>) {
        // SeqCst, then wake: barrier waiters may sleep on the pool's parker.
        self.cancelled.store(true, Ordering::SeqCst);
        if let Some(w) = self.waits() {
            w.sync.wake();
        }
        let fresh = Box::into_raw(Box::new(payload));
        if self
            .panic
            .compare_exchange(
                core::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            // SAFETY: `fresh` came from `Box::into_raw` just above and was not stored.
            drop(unsafe { Box::from_raw(fresh) });
        }
    }

    pub(crate) fn take_panic(&self) -> Option<Box<dyn Any + Send>> {
        let p = self.panic.swap(core::ptr::null_mut(), Ordering::AcqRel);
        // SAFETY: a non-null value was stored by `fail` from `Box::into_raw`
        // and `swap` hands it to exactly one taker.
        (!p.is_null()).then(|| *unsafe { Box::from_raw(p) })
    }

    pub(crate) fn size(&self) -> usize {
        self.size
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Waits until every dispatched participant has finished: a staged wait
    /// (spin, yield, then sleep on the pool's parker until the last member's
    /// decrement wakes it), throttled when the root scope is oversubscribed.
    pub(crate) fn join(&self) {
        if self.done.is_done() {
            return;
        }
        let mut waiter = self.waiter();
        self.done.wait(self.waits().map(|w| &w.sync), &mut waiter);
        if waiter.slept() {
            if let Some(w) = self.waits() {
                w.join_sleeps.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Sense-reversing barrier over the section's participants; `false` when
    /// a participant failed, so that peers can leave instead of waiting. Waits
    /// like [`Self::join`].
    pub(crate) fn barrier(&self) -> bool {
        let mut waiter = self.waiter();
        let passed =
            self.barrier
                .arrive(&self.cancelled, self.waits().map(|w| &w.sync), &mut waiter);
        if waiter.slept() {
            if let Some(w) = self.waits() {
                w.barrier_sleeps.fetch_add(1, Ordering::Relaxed);
            }
        }
        passed
    }
}

/// Joins a section's dispatched work when dropped, also on unwind.
pub(crate) struct JoinGuard<'a>(pub(crate) &'a Section);

impl Drop for JoinGuard<'_> {
    fn drop(&mut self) {
        self.0.join();
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        drop(self.take_panic());
    }
}

/// Lends reserved members to Rayon while alive.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) struct LendGuard<'a> {
    awake: &'a Awake,
    ids: &'a [usize],
}

impl<'a> LendGuard<'a> {
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn new(awake: &'a Awake, ids: &'a [usize]) -> Self {
        awake.lend(ids, true);
        LendGuard { awake, ids }
    }
}

impl Drop for LendGuard<'_> {
    fn drop(&mut self) {
        self.awake.lend(self.ids, false);
    }
}

/// `fanout[q]` for `q in 0..=width`: the fan-out of a team section of `q`
/// participants priced from `row` ([`WidthCosts::section_fanout`]).
///
/// ponytail: `O(width^2)` row lookups, once per pool build or calibration
/// (about 4.5 k at 96 threads); bound the fan-out search if pools reach
/// thousands of threads.
fn fanouts(row: &WidthCosts, width: usize) -> Box<[u16]> {
    (0..=width)
        .map(|q| u16::try_from(row.section_fanout(q)).unwrap_or(0))
        .collect()
}

/// The positions of group `k` of a two-level section of `dispatched` targets
/// in `fanout` groups: contiguous ranges over `0..dispatched` whose lengths
/// differ by at most one, longer ones first.
fn group(dispatched: usize, fanout: usize, k: usize) -> core::ops::Range<usize> {
    let (base, r) = (dispatched / fanout, dispatched % fanout);
    let start = k * base + k.min(r);
    start..start + base + usize::from(k < r)
}

/// The group of position `pos` ([`group`]).
fn group_at(dispatched: usize, fanout: usize, pos: usize) -> core::ops::Range<usize> {
    let (base, r) = (dispatched / fanout, dispatched % fanout);
    let long = r * (base + 1);
    group(
        dispatched,
        fanout,
        if pos < long {
            pos / (base + 1)
        } else {
            r + (pos - long) / base
        },
    )
}

/// The fewest dispatched targets with a two-level fan-out in `fanout`
/// (indexed by participants), `usize::MAX` when there is none.
fn two_level_from(fanout: &[u16]) -> usize {
    fanout
        .iter()
        .position(|&f| f != 0)
        .map_or(usize::MAX, |q| q - 1)
}
