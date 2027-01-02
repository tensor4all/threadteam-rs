//! Reserved awake members: the scoped authority [`TeamExec`].

use crate::awake::{Awake, Geometry, JoinGuard, Section};
use crate::cost::{
    pays_at, section_cost, width_for_by, width_for_split_by, DispatchCosts, SplitCost,
    TransferRate, WidthCosts,
};
use crate::domain_map::{serial_map, DomainKey, ParticipantPlace, Resolved};
use crate::error::Error;
use crate::policy::{WaitOverride, WaitPolicy};
use crate::split;
use crate::track::Track;
use core::fmt;
use core::num::NonZeroUsize;
use core::time::Duration;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Arc, OnceLock};

/// A peer of a team section panicked: barriers return this so that the other
/// participants can leave the section instead of waiting forever.
///
/// # Examples
///
/// ```
/// assert!(threadteam::Cancelled.to_string().contains("panicked"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a participant of the team section panicked; leave the section")]
pub struct Cancelled;

/// The view one participant has of the section it runs.
///
/// Participant `0` is the leader (the thread that called
/// [`TeamExec::run_with`]); `1..size` are the reserved members. All
/// participants of a section run at the same time on distinct threads, so
/// [`barrier`](Participant::barrier) is safe to use.
pub struct Participant<'a> {
    index: usize,
    section: &'a Section,
}

impl Participant<'_> {
    /// This participant's index in `0..size`; `0` is the leader.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Number of participants of the section.
    pub fn size(&self) -> usize {
        self.section.size()
    }

    /// Waits until every participant reached the barrier.
    ///
    /// # Errors
    ///
    /// [`Cancelled`] when a participant of this section panicked: return from
    /// the closure (propagating the error is fine) so that the team can join
    /// and the panic reach the leader. Use `?` or return early; do not wait
    /// again.
    pub fn barrier(&self) -> Result<(), Cancelled> {
        if self.section.barrier() {
            Ok(())
        } else {
            Err(Cancelled)
        }
    }

    /// Whether a participant of this section has panicked.
    pub fn is_cancelled(&self) -> bool {
        self.section.is_cancelled()
    }
}

/// Exclusive authority over a set of reserved pool members, for one scope.
///
/// Obtained from [`Exec::team`](crate::Exec::team); the `'team` lifetime is
/// the reservation, so the authority cannot escape the callback:
///
/// * It is neither `Clone` nor `Copy`; entries ([`run`](Self::run),
///   [`split`](Self::split)) consume it. Successive phases use
///   [`reborrow`](Self::reborrow), which locks the parent while it lives.
/// * The team is the leader (the calling thread, participant 0) plus
///   `budget - 1` pool workers. Before any section runs, every participant
///   acknowledged on its own thread (a rendezvous), so barriers inside
///   sections cannot deadlock for lack of threads.
/// * Every wait of a team is a staged episode (`docs/design/waiting.md`): a
///   reserved member waiting for work, the leader in a section's join, and a
///   participant in a barrier spin with one PAUSE per poll for the pool's spin
///   budget ([`PoolBuilder::spin_polls`](crate::PoolBuilder::spin_polls)), yield
///   a few times, then sleep until woken. Members run no unrelated Rayon job and
///   do not leave on a timeout, also between sections and during a long serial
///   phase of the leader; they are returned when the scope ends. In a root scope
///   with more participants than CPUs in the caller's affinity mask the spin is
///   throttled to 100 polls, so waiters free their CPUs quickly.
/// * If the pool pins members
///   ([`PoolBuilder::proc_bind`](crate::PoolBuilder::proc_bind)),
///   member `k` of a root scope (participant `k >= 1`) runs on the `k`-th CPU of
///   the calling thread's set, and restores its own mask afterwards. The leader
///   is pinned to the first CPU of that set. A [`Team`](crate::Team) pins all its
///   participants once, when it is made, and its scopes move nobody. A
///   vendor call goes through [`external`](Self::external), which widens the
///   leader to the whole set for that call.
/// * A panic in any participant propagates to the leader after every
///   dispatched share has finished; the reservation is released.
///
/// A team of one (serial token, budget one) runs sections inline.
///
/// # Examples
///
/// ```
/// use std::sync::atomic::{AtomicUsize, Ordering};
/// use threadteam::{Exec, Pool};
///
/// let pool = Pool::builder().threads(4).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
/// let mut exec = Exec::new(&pool, 4)?;
/// let hits = AtomicUsize::new(0);
/// let outcome = exec.team(|mut team| {
///     let size = team.size().get();
///     team.reborrow().run(|_i, _n| {
///         hits.fetch_add(1, Ordering::Relaxed);
///     });
///     team.run_with(|p| {
///         p.barrier().ok(); // all participants are running, or `Cancelled`
///     });
///     size
/// });
/// // `Err(Refused::Unavailable)` would mean: take a barrier-free path.
/// let size = outcome.expect("idle pool"); // 4, or 1 without the `parallel` feature
/// assert_eq!(hits.into_inner(), size);
/// # Ok::<(), threadteam::Error>(())
/// ```
///
/// The authority cannot be duplicated:
///
/// ```compile_fail
/// fn needs_clone<T: Clone>() {}
/// needs_clone::<threadteam::TeamExec<'static>>();
/// ```
///
/// ```compile_fail
/// fn needs_copy<T: Copy>() {}
/// needs_copy::<threadteam::TeamExec<'static>>();
/// ```
///
/// It cannot be used twice, nor escape the scope:
///
/// ```compile_fail
/// let mut exec = threadteam::Exec::serial();
/// exec.team(|team| {
///     team.run(|_, _| {});
///     team.run(|_, _| {}); // `run` consumed the authority
/// });
/// ```
///
/// ```compile_fail
/// let mut exec = threadteam::Exec::serial();
/// let escaped = exec.team(|team| team); // the reservation ends with the scope
/// ```
///
/// The parent is unusable while a reborrow or child reservation lives:
///
/// ```compile_fail
/// let mut exec = threadteam::Exec::serial();
/// exec.team(|mut team| {
///     let child = team.reborrow();
///     team.run(|_, _| {}); // `child` still borrows `team`
///     child.run(|_, _| {});
/// });
/// ```
///
/// ```compile_fail
/// let mut exec = threadteam::Exec::serial();
/// exec.team(|team| {
///     // `split` consumed the parent; the callback cannot reach it.
///     team.split(&[1], |_, _child| {
///         team.run(|_, _| {});
///     })
/// });
/// ```
///
/// A child cannot leave its callback:
///
/// ```compile_fail
/// use std::sync::Mutex;
/// let mut exec = threadteam::Exec::serial();
/// let slot: Mutex<Option<threadteam::TeamExec<'static>>> = Mutex::new(None);
/// exec.team(|team| {
///     let _ = team.split(&[1], |_, child| {
///         *slot.lock().unwrap() = Some(child);
///     });
/// });
/// ```
#[must_use = "a TeamExec is exclusive authority over reserved members; run a section"]
pub struct TeamExec<'team> {
    pub(crate) awake: Option<&'team Awake>,
    /// Pool slots of the members; team index `t >= 1` is `ids[t - 1]`.
    pub(crate) ids: &'team [usize],
    pub(crate) policy: WaitPolicy,
    pub(crate) track: Track,
    /// The root scope of this authority is oversubscribed: it has more
    /// participants than the caller's CPU set has CPUs. Fixed at root-scope
    /// entry, inherited by reborrows, splits and `fork` children, and put on
    /// every [`Section`] so that nested sections of an oversubscribed root
    /// know it too.
    pub(crate) over: bool,
    /// The NUMA node of this authority's leader, `pin::NO_NODE` if unknown: the
    /// placement's `P[0]` for a root scope, the leading member's recorded node
    /// for a split child. Fixed for the authority's life, during which no
    /// whole-team scope of the same team can run.
    pub(crate) lead_node: u16,
    /// The leader pin this scope stands on (`pin::Owner`): its root scope's own, or
    /// the [`Team`](crate::Team)'s; `pin::NO_OWNER` when it placed no leader.
    /// Inherited by reborrows and children. [`external`](Self::external) widens
    /// that placement and no other.
    pub(crate) owner: crate::pin::Owner,
    /// The resolved placement of this scope ([`TeamExec::places`]): set when
    /// the scope opens (what its root scope pinned, or the token's), looked
    /// up on the first read for a child of `split` or `fork`.
    pub(crate) map: TeamMap<'team>,
    /// The parent placement of a child of `split` or `fork`, and the
    /// participants it took; `None` for a scope.
    pub(crate) origin: Option<TeamOrigin<'team>>,
    /// The team's workspace, for a scope that belongs to a [`Team`](crate::Team).
    pub(crate) ws: Option<crate::workspace::WsCtx<'team>>,
}

pub(crate) enum TeamMap<'team> {
    Owned(OnceLock<Arc<Resolved>>),
    Borrowed(&'team OnceLock<Arc<Resolved>>),
}

impl TeamMap<'_> {
    pub(crate) fn lock(&self) -> &OnceLock<Arc<Resolved>> {
        match self {
            Self::Owned(lock) => lock,
            Self::Borrowed(lock) => lock,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TeamOrigin<'team> {
    parent: &'team Resolved,
    start: usize,
    share: usize,
}

/// How the members of a split are divided.
pub(crate) enum Plan<'a> {
    Sizes(&'a [usize]),
    Even { size: usize, children: usize },
}

impl Plan<'_> {
    pub(crate) fn children(&self) -> usize {
        match self {
            Plan::Sizes(s) => s.len(),
            Plan::Even { children, .. } => *children,
        }
    }

    /// Team index of child `c`'s leader and its size.
    pub(crate) fn child(&self, c: usize) -> (usize, usize) {
        match self {
            Plan::Sizes(s) => (s[..c].iter().sum(), s[c]),
            Plan::Even { size, children } => {
                let q = size / children;
                let r = size % children;
                (c * q + c.min(r), split::share(*size, *children, c))
            }
        }
    }
}

impl<'team> TeamExec<'team> {
    /// Number of participants: the leader plus the reserved members.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::Exec;
    /// Exec::serial().team(|team| assert_eq!(team.size().get(), 1)).unwrap();
    /// ```
    pub fn size(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.ids.len() + 1).unwrap_or(NonZeroUsize::MIN)
    }

    /// The cost of one section of `width` participants on this team: the steady
    /// state of [`DispatchKind::Team`](crate::DispatchKind::Team), at the node
    /// count of the team's placement (see [`Exec::dispatch_cost`](crate::Exec::dispatch_cost)).
    /// [`Duration::MAX`] for a team of one or
    /// `width < 2`; `width` is clamped to the size.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use threadteam::Exec;
    ///
    /// Exec::serial().team(|team| {
    ///     assert_eq!(team.dispatch_cost(2.try_into().unwrap()), Duration::MAX);
    /// }).unwrap();
    /// ```
    pub fn dispatch_cost(&self, width: NonZeroUsize) -> Duration {
        let width = width.min(self.size());
        if width.get() < 2 {
            return Duration::MAX;
        }
        section_cost(self.priced(), width)
    }

    /// The pool's effective team row and the node count this team's sections
    /// are priced at (that of its placement when the row has a multi-node
    /// term, else 1), read once per decision ([`Exec::dispatch_cost`](crate::Exec::dispatch_cost)).
    fn priced(&self) -> Option<(&'team WidthCosts, NonZeroUsize)> {
        self.awake
            .map(|a| (a.team_row(), a.team_nodes(|| self.lead_node, self.ids)))
    }

    /// The [`DispatchCosts`] of the pool this team belongs to
    /// ([`DispatchCosts::host_default`] for a team of one that never touched a
    /// pool). For consumers that carry a shape of the team without the authority.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{DispatchCosts, Exec};
    ///
    /// Exec::serial().team(|team| {
    ///     assert_eq!(team.dispatch_costs(), DispatchCosts::host_default());
    /// }).unwrap();
    /// ```
    pub fn dispatch_costs(&self) -> DispatchCosts {
        self.awake
            .map_or_else(DispatchCosts::host_default, |a| a.dispatch_costs())
    }

    /// [`Exec::pays`](crate::Exec::pays) for this team.
    pub fn pays(&self, estimate: Duration, sections: u32, width: NonZeroUsize) -> bool {
        pays_at(estimate, sections, self.dispatch_cost(width))
    }

    /// [`Exec::width_for`](crate::Exec::width_for) for this team.
    pub fn width_for(&self, estimate: Duration, sections: u32) -> NonZeroUsize {
        if self.size().get() < 2 {
            return NonZeroUsize::MIN;
        }
        let priced = self.priced();
        width_for_by(estimate, sections, self.size(), |k| {
            section_cost(priced, k.min(self.size()))
        })
    }

    /// [`Exec::width_for_split`](crate::Exec::width_for_split) for this team.
    pub fn width_for_split(&self, split: SplitCost) -> NonZeroUsize {
        if self.size().get() < 2 {
            return NonZeroUsize::MIN;
        }
        let priced = self.priced();
        width_for_split_by(
            split,
            self.size(),
            |k| section_cost(priced, k.min(self.size())),
            TransferRate::host_default(),
        )
    }

    /// The effective waiting policy of this scope.
    pub fn policy(&self) -> WaitPolicy {
        self.policy
    }

    /// The same authority with `over` applied to the scoped policy.
    ///
    /// Children inherit the effective policy. An override never weakens a
    /// reservation: members stay reserved and run no unrelated Rayon job
    /// whatever the policy says. The policy of the *root* reservation governs
    /// the idle interval after it ends; a child's override expires when the
    /// child returns and cannot release the parent's members.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use threadteam::{Exec, WaitOverride};
    ///
    /// Exec::serial().team(|team| {
    ///     let team = team.with_wait(WaitOverride::new().idle_spin(Duration::ZERO));
    ///     assert_eq!(team.policy().idle_spin(), Duration::ZERO);
    /// }).unwrap();
    /// ```
    pub fn with_wait(mut self, over: WaitOverride) -> Self {
        self.policy = self.policy.with(over);
        self
    }

    /// Lends the authority for one phase; the parent is locked meanwhile.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::Exec;
    /// Exec::serial().team(|mut team| {
    ///     team.reborrow().run(|_, _| {});
    ///     team.run(|_, _| {});
    /// }).unwrap();
    /// ```
    pub fn reborrow(&mut self) -> TeamExec<'_> {
        TeamExec {
            awake: self.awake,
            ids: self.ids,
            policy: self.policy,
            track: self.track.alias(),
            over: self.over,
            lead_node: self.lead_node,
            owner: self.owner,
            map: TeamMap::Borrowed(self.map.lock()),
            origin: self.origin,
            ws: self.ws,
        }
    }

    /// [`reborrow`](Self::reborrow) for the children of a reservation: their
    /// reservations take the next nesting depth, so their entries are
    /// disjoint from the live ones of this scope.
    pub(crate) fn reborrow_nested(&mut self) -> TeamExec<'_> {
        let mut nested = self.reborrow();
        if let Some(ws) = nested.ws.as_mut() {
            ws.depth += 1;
        }
        nested
    }

    /// Runs `f` on the calling thread with its CPU mask widened to the whole
    /// set `S` the root scope was placed on, for a vendor call that creates its
    /// own thread team.
    ///
    /// This is the leader's half of the rule whose member half is
    /// [`Exec::external`](crate::Exec::external). A placed root scope pins the
    /// leader to `S[0]` for its whole life (see
    /// [`PoolBuilder::proc_bind`](crate::PoolBuilder::proc_bind)),
    /// and a vendor library (OpenMP, OpenBLAS, a LAPACK provider) creates its
    /// team from the calling thread, so a one-CPU caller would confine the whole
    /// library team to that CPU. Here the leader's mask is set to `S` before
    /// `f` and to `{S[0]}` after it, on return and on unwind. The same holds for
    /// anything else `f` starts that inherits the mask, such as a thread or a child
    /// process.
    ///
    /// # Cost
    ///
    /// **Two `sched_setaffinity` calls per call, paid every time**, inside
    /// whatever the caller is timing: a call does not remember that an earlier
    /// one already widened, and the restore is never skipped. The default path,
    /// a scope that makes no vendor call, pays nothing. Measured microseconds
    /// are in `docs/design/placement.md`. Make one call around the whole vendor
    /// region rather than one per vendor call.
    ///
    /// # Contract
    ///
    /// * The calling thread is the only one whose mask changes.
    /// * A refused widening leaves the thread as it was, on `{S[0]}`; `f` still
    ///   runs, and nothing is restored because nothing changed. A refused
    ///   restore leaves the thread wide until the scope ends, when its mask is
    ///   set back to `S` anyway.
    /// * Takes `&mut self`, so `f` cannot reach this team: no section is
    ///   dispatched while the leader is wide, and the leader needs no placement
    ///   check before a section. That is how the rule is kept at no cost.
    /// * The members stay reserved (spinning or parked per the team's
    ///   [`WaitPolicy`]); they are **not** lent. Their CPUs are in `S` minus `S[0]`, which
    ///   the vendor team may also use: to give them to Rayon, use
    ///   [`Exec::external`](crate::Exec::external) instead.
    /// * Where this scope placed nobody (pinning off, a mask smaller than the team,
    ///   a team of one, a thread that is not the leader of a root scope or the
    ///   creator of a placed `Team`, a non-Linux target) this is a plain call
    ///   to `f`.
    /// * Only the placement this scope stands on is widened. A serial scope, or a
    ///   scope of another pool that was not placed, on the thread of a placed
    ///   `Team` is a plain call to `f` too: **`f` then runs on the leader's one
    ///   CPU**. Call `external` on a scope of the `Team`'s own token instead.
    ///   [`widenable`](Self::widenable) tells the two apart.
    /// * The same holds under the temporary pin of a plain pool, with no `Team`
    ///   there: a serial scope inside a one-slot region of a pool with
    ///   [`PoolBuilder::cpus`](crate::PoolBuilder::cpus) (`fork`, `for_ranges`,
    ///   `broadcast`, `Exec::external`, `team`), or inside a placed root scope, is a
    ///   plain call, and **`f` runs on the one CPU of that region or scope, in debug
    ///   and release builds alike**. If the vendor call needs a wider mask, move it
    ///   outside the region. Where the region is a scope of
    ///   [`Exec::team`](crate::Exec::team), calling `external` on that scope
    ///   instead of the serial one widens too.
    /// * When `f` ends that placement, the thread keeps the mask it got back.
    ///
    /// # Panics
    ///
    /// With `debug_assertions` on, before `f` runs, when the calling thread is on the
    /// one CPU of a placed `Team`'s leader and this is not a scope of that `Team`'s
    /// token. Without `debug_assertions` that call is made on the one CPU.
    ///
    /// It does not panic on a thread that nobody placed, nor inside the `external` of
    /// the scope that owns the placement if widening succeeded, as the thread is wide
    /// then (a refused widening can leave it on the one CPU, and the nested call
    /// panics). Nor does it where a plain pool's scope or one-slot region, and no
    /// `Team`, pinned the thread: `f` runs on that one CPU in every build (see the
    /// contract above for what to do).
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::Exec;
    /// let got = Exec::serial().team(|mut team| team.external(|| 7)).unwrap();
    /// assert_eq!(got, 7);
    /// ```
    ///
    /// The closure cannot reach the team, so no section runs while the leader
    /// is wide:
    ///
    /// ```compile_fail
    /// use threadteam::Exec;
    /// Exec::serial().team(|mut team| {
    ///     team.external(|| team.reborrow().run(|_, _| {}));
    /// }).unwrap();
    /// ```
    #[track_caller]
    pub fn external<R>(&mut self, f: impl FnOnce() -> R) -> R {
        crate::pin::widened(self.owner, f)
    }

    /// Whether this scope owns the placement the calling thread has now, which is the
    /// one that [`external`](Self::external) widens.
    ///
    /// This is a query of ownership, not of the mask. `true` does not guarantee that
    /// the system grants the wider mask, and `false` does not say that a foreign call
    /// would be confined to one CPU: only that `external` widens nothing.
    ///
    /// `false` is harmless on a thread that nobody placed. On the leader of a placed
    /// [`Team`](crate::Team) it means that this is not a scope of the `Team`'s own
    /// token (a serial scope, say): `external` then [panics](Self::external) in a
    /// debug build and runs a vendor call on the leader's one CPU in a release build,
    /// unless it is called inside the `external` of a scope of that token, and that
    /// one did widen the thread.
    ///
    /// It is `false` too for a serial scope under the temporary pin of a plain pool,
    /// such as inside a one-slot region of a pool with
    /// [`PoolBuilder::cpus`](crate::PoolBuilder::cpus). No `Team` is involved there, so
    /// `external` does not panic: it runs the callback on the region's one CPU, in
    /// debug and release builds alike. If the vendor call needs a wider mask, move it
    /// outside the region.
    ///
    /// It is `false` as well on a member that leads a child of [`split`](Self::split)
    /// or [`fork`](Self::fork), and off Linux.
    ///
    /// One thread-local read: no system call, no panic.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::Exec;
    /// // A serial scope stands on no placement.
    /// assert!(!Exec::serial().team(|team| team.widenable()).unwrap());
    /// ```
    pub fn widenable(&self) -> bool {
        crate::pin::widens(self.owner)
    }

    /// Runs `f(index, size)` on every participant at once and returns when
    /// all have finished.
    ///
    /// The leader runs `f(0, size)` on the calling thread and the members run
    /// the other indices, each on its own thread. A panic in any participant
    /// is re-raised on the leader after all shares finished. Use
    /// [`run_with`](Self::run_with) for a barrier.
    ///
    /// Dispatch writes to the members' slots and allocates nothing.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::atomic::{AtomicUsize, Ordering};
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(3).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let sum = AtomicUsize::new(0);
    /// Exec::new(&pool, 3)?.team(|team| {
    ///     team.run(|i, n| { sum.fetch_add(i + 10 * n, Ordering::Relaxed); });
    /// }).expect("idle pool");
    /// let n = pool.width().get().min(3); // 1 without the `parallel` feature
    /// assert_eq!(sum.into_inner(), (0..n).sum::<usize>() + n * 10 * n);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn run<F>(self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.run_with(move |p| f(p.index(), p.size()));
    }

    /// Like [`run`](Self::run), with a [`Participant`] that offers a barrier.
    ///
    /// # Panics
    ///
    /// Re-raises the panic of any participant, after every share finished.
    /// A participant that panics cancels the section's barriers, so peers
    /// blocked in [`Participant::barrier`] return `Err(Cancelled)`.
    pub fn run_with<F>(self, f: F)
    where
        F: Fn(&Participant<'_>) + Sync,
    {
        let track = &self.track;
        let _released = track.release();
        let body = |p: &Participant<'_>| {
            let _live = track.task();
            f(p);
        };
        let ids = self.ids;
        let geometry = Geometry {
            dispatched: ids.len(),
            size: ids.len() + 1,
            over: self.over,
        };
        section(self.awake, &|pos| ids[pos], &body, geometry);
    }

    /// Places every member on its own CPU of `placement`: member `k`
    /// (participant `k >= 1`) pins itself onto `placement.get(k)`. The caller
    /// has checked that the placement has a CPU for every participant; nothing
    /// wraps. The leader, participant 0, is not pinned here but by the caller, to
    /// `placement.get(0)` (`S[0]`), the CPU no member takes.
    ///
    /// One section of the existing machinery, so all participants are on their
    /// own threads; it also serves as the rendezvous that precedes any user
    /// section. Each member changes its own affinity, saves its previous mask
    /// first (once per reservation) and reads the new one back. `false` when a
    /// member's pin was refused or did not take effect.
    pub(crate) fn pin_section(&mut self, placement: &crate::pin::Placement) -> bool {
        let awake = self.awake;
        let ids = self.ids;
        let all = core::sync::atomic::AtomicBool::new(true);
        self.reborrow().run_with(|p| {
            let _ = p.barrier();
            // Participant `k >= 1` runs on the worker of slot `ids[k - 1]`
            // (`Awake::publish`), the thread that owns the slot's saved mask.
            if let (Some(awake), Some(k)) = (awake, p.index().checked_sub(1)) {
                let placed = placement
                    .get(k + 1)
                    .is_some_and(|cpu| awake.pin_member(ids[k], cpu));
                if !placed {
                    all.store(false, core::sync::atomic::Ordering::Relaxed);
                }
            }
        });
        // The section joined every member, which orders their stores before this.
        all.into_inner()
    }

    /// The section a root scope runs instead of the pin section when the caller's
    /// set is too small to give every participant its own CPU: every member
    /// restores the mask it saved before an earlier pin section of this
    /// reservation (a no-op for a member that is not pinned), so a persistent
    /// team does not keep a placement from a wider set. It also serves as the
    /// rendezvous that precedes any user section, like the pin section.
    pub(crate) fn unpin_section(&mut self) {
        let awake = self.awake;
        let ids = self.ids;
        self.reborrow().run_with(|p| {
            let _ = p.barrier();
            // Participant `k >= 1` runs on the worker of slot `ids[k - 1]`
            // (`Awake::publish`), which is the only thread allowed to restore
            // that slot's saved mask.
            if let (Some(awake), Some(k)) = (awake, p.index().checked_sub(1)) {
                // A refusal stays in the slot (`Awake::any_refused`).
                let _ = awake.unpin_member(ids[k]);
            }
        });
    }

    /// Divides the team into child reservations of the given sizes.
    ///
    /// Child `c` gets `sizes[c]` participants: its leader and its members are
    /// a subset of this team's. Child 0 is led by the calling thread, the
    /// others by one of the parent's members. `f(c, child)` runs on the
    /// child's leader; the child can [`run`](Self::run) sections on its own
    /// members, concurrently with its siblings, or split again. Members the
    /// sizes leave over stay parked. When this call returns, every child has
    /// finished and the members are back in the parent, which was consumed
    /// and is not reachable from the callback.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSplit`] (nothing runs) when `sizes` is empty, contains
    /// a zero, or sums to more than [`size`](Self::size).
    ///
    /// # Panics
    ///
    /// Re-raises a panic from any child after all children finished.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::atomic::{AtomicUsize, Ordering};
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(4).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let total = AtomicUsize::new(0);
    /// Exec::new(&pool, 4)?.team(|team| {
    ///     let _ = team.split(&[2, 2], |c, child| {
    ///         child.run(|i, n| { total.fetch_add(100 * c + 10 * n + i, Ordering::Relaxed); });
    ///     });
    /// }).expect("idle pool");
    /// // Without the `parallel` feature the pool has width 1 and `split` refuses.
    /// if pool.width().get() == 4 {
    ///     assert_eq!(total.into_inner(), 2 * 20 + 1 + 2 * (100 + 20) + 1);
    /// }
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn split<F>(self, sizes: &[usize], f: F) -> Result<(), Error>
    where
        F: for<'c> Fn(usize, TeamExec<'c>) + Sync,
    {
        let total = self.ids.len() + 1;
        let sum = sizes.iter().try_fold(0usize, |a, &s| a.checked_add(s));
        if sizes.is_empty() || sizes.contains(&0) || sum.is_none_or(|s| s > total) {
            return Err(Error::InvalidSplit);
        }
        self.split_plan(&Plan::Sizes(sizes), f);
        Ok(())
    }

    /// Divides the team into `children` equal parts (shares differ by at
    /// most one and sum to the team size), like [`Exec::fork`](crate::Exec::fork).
    ///
    /// `children` is clamped to the team size; zero does nothing. See
    /// [`split`](Self::split) for the semantics.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(4).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// Exec::new(&pool, 4)?.team(|team| {
    ///     team.fork(2, |_c, child| assert!(child.size().get() <= 2));
    /// }).expect("idle pool");
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn fork<F>(self, children: usize, f: F)
    where
        F: for<'c> Fn(usize, TeamExec<'c>) + Sync,
    {
        let size = self.ids.len() + 1;
        let children = children.min(size);
        if children == 0 {
            return;
        }
        self.split_plan(&Plan::Even { size, children }, f);
    }

    /// Whether [`reserve`](Self::reserve) on this token can avoid
    /// [`WorkspaceError::NoWorkspace`](crate::WorkspaceError::NoWorkspace).
    /// Stable for the token's life, and unchanged across
    /// [`reborrow`](Self::reborrow), [`split`](Self::split) and
    /// [`fork`](Self::fork) children wherever `reserve` behaves the same.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool};
    /// let pool = Pool::builder().threads(1).build()?;
    /// let team = pool.into_team(1).expect("an idle pool");
    /// team.exec(1).team(|mut t| {
    ///     assert!(t.has_workspace());
    ///     assert!(t.reborrow().has_workspace());
    /// }).unwrap();
    /// Exec::serial().team(|t| assert!(!t.has_workspace())).unwrap();
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn has_workspace(&self) -> bool {
        self.ws.is_some()
    }

    /// The largest [`per_member`](crate::WorkspaceReq::per_member) size that every participant
    /// of the team can hold at once under the workspace's cap: the cap
    /// ([`Team::workspace_stats`](crate::Team::workspace_stats)) over the width of the team,
    /// rounded down to pages. `None` without a workspace.
    ///
    /// It is the same on every token of the team, [`split`](Self::split) and
    /// [`fork`](Self::fork) children included, however narrow. So a caller can choose between
    /// the workspace and storage of its own from sizes alone, before it reserves, and concurrent
    /// children that each stay within the limit do not run into the cap together.
    ///
    /// That holds as long as
    ///
    /// - each participant is in one reservation at a time. A caller that reserves again below a
    ///   live reservation has to count both, and the outer one with the size its entries have
    ///   kept from earlier use, not with the size it asked for (live reservations also count any
    ///   growth they still have pending);
    /// - no request has a [`per_domain`](crate::WorkspaceReq::per_domain) part: the limit leaves
    ///   no room for panels;
    /// - every reservation of the team stayed within the limit. Entries never shrink while they
    ///   are in use, so one that grew beyond the limit takes the room of another until it is
    ///   idle and evicted under pressure (a later request on that same entry smaller than it
    ///   frees and regrows it), or [`Team::clear_workspace`](crate::Team::clear_workspace) gives
    ///   it back.
    ///
    /// The limit follows [`Team::set_workspace_limit`](crate::Team::set_workspace_limit): a token
    /// taken later sees the new one. After lowering the cap, clear the workspace as well if it
    /// may hold entries from before.
    ///
    /// A cap of less than one page per participant gives `Some(0)`. No request fits then, so the
    /// comparison with a size needs no special case.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool};
    /// let pool = Pool::builder()
    ///     .threads(2)
    ///     .workspace_limit(8 << 20)
    ///     .acquire_timeout(std::time::Duration::from_secs(10))
    ///     .build()?;
    /// let width = pool.width().get(); // 1 without the `parallel` feature
    /// let mut team = pool.into_team(width).expect("an idle pool");
    /// let share = Some((8 << 20) / width);
    /// team.exec(width)
    ///     .team(|t| assert_eq!(t.workspace_member_limit(), share))
    ///     .unwrap();
    /// // a token of one participant still has its share only
    /// team.exec(1)
    ///     .team(|t| assert_eq!(t.workspace_member_limit(), share))
    ///     .unwrap();
    /// team.set_workspace_limit(1);
    /// team.exec(width)
    ///     .team(|t| assert_eq!(t.workspace_member_limit(), Some(0)))
    ///     .unwrap();
    /// Exec::serial().team(|t| assert_eq!(t.workspace_member_limit(), None)).unwrap();
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn workspace_member_limit(&self) -> Option<usize> {
        self.ws.as_ref().map(|ws| ws.store.member_limit())
    }

    /// The place of every participant of this scope, in participant order;
    /// `len() == size()` (v1 specification §3.3).
    ///
    /// The scope reports where its participants are pinned. A root scope that
    /// pinned its members reports that placement (the same function
    /// [`Exec::places`](crate::Exec::places) reads, over the leader's mask);
    /// a scope that pinned nobody (pinning off, a mask or a place with fewer
    /// CPUs than participants, no mask off Linux) reports one
    /// [`DomainKey::UNKNOWN`] domain. A scope that runs on a
    /// [`Team`](crate::Team)'s existing placement (a narrower or reborrowed
    /// scope) reports the team's, as its token does. The children of
    /// [`split`](Self::split) and [`fork`](Self::fork) report the places their
    /// members inherited from the parent, as the children of
    /// [`Exec::fork`](crate::Exec::fork) do.
    ///
    /// The map is resolved when the scope opens (a child: on its first read)
    /// and cached in the pool: reading it allocates nothing on a warm path.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// Exec::new(&pool, 2)?.team(|team| {
    ///     assert_eq!(team.places().len(), team.size().get());
    ///     assert!(!team.domains().is_empty());
    ///     assert!(team.domain_index(0).unwrap() < team.domains().len());
    /// }).expect("idle pool");
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn places(&self) -> &[ParticipantPlace] {
        self.resolved().places()
    }

    /// The place of participant `p`; `None` when `p >= size()`. See
    /// [`places`](Self::places).
    pub fn place(&self, p: usize) -> Option<ParticipantPlace> {
        self.places().get(p).copied()
    }

    /// The scope's distinct domains, in order of first appearance in
    /// participant order; never empty. See [`places`](Self::places).
    pub fn domains(&self) -> &[DomainKey] {
        self.resolved().domains()
    }

    /// The index of participant `p`'s domain in [`domains`](Self::domains);
    /// `None` when `p >= size()`.
    pub fn domain_index(&self, p: usize) -> Option<usize> {
        self.resolved().domain_index(p)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn node_locator(&self) -> impl Fn(usize) -> crate::NodeKey + Sync + use<'team> {
        let awake = self.awake;
        move |cpu| awake.map_or(crate::NodeKey::UNKNOWN, |a| a.placer.keys_of(cpu).0)
    }

    /// This scope's resolved placement.
    pub(crate) fn resolved(&self) -> &Arc<Resolved> {
        self.map
            .lock()
            .get_or_init(|| match (self.awake, self.origin) {
                (Some(awake), Some(o)) => awake.placer.child(o.parent, o.start, o.share),
                (Some(awake), None) => awake.placer.unknown(self.size().get()),
                (None, _) => serial_map(),
            })
    }

    /// A handle on the resolved placement that does not borrow the scope.
    pub(crate) fn resolved_arc(&self) -> Arc<Resolved> {
        Arc::clone(self.resolved())
    }

    /// This scope, reporting the outermost placement over the explicit mask
    /// `cpus` (OS ids) instead of what its root scope pinned, for tests that
    /// place a synthetic machine.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn placed_on(self, cpus: &[usize], bind: crate::ProcBind) -> TeamExec<'team> {
        let awake = self.awake.expect("a pooled scope");
        let size = self.size().get();
        TeamExec {
            map: TeamMap::Owned(OnceLock::from(awake.placer.root_on(cpus, bind, size))),
            origin: None,
            ..self
        }
    }

    /// The nesting level, partition and parent place this scope's region
    /// inherited; `None` at the outermost level or without a placed parent.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn inherited(&self) -> Option<(usize, crate::places::Partition, usize)> {
        self.resolved().inherited()
    }

    fn split_plan<F>(self, plan: &Plan<'_>, f: F)
    where
        F: for<'c> Fn(usize, TeamExec<'c>) + Sync,
    {
        let track = &self.track;
        let _released = track.release();
        let (awake, ids, policy, over) = (self.awake, self.ids, self.policy, self.over);
        let (lead_node, owner, ws) = (self.lead_node, self.owner, self.ws);
        // The parent's placement, looked up here, on the scope's leader.
        let parent = self.awake.map(|_| self.resolved().as_ref());
        split_raw(awake, ids, plan, over, |c, child_ids| {
            let _live = track.task();
            // Child `c > 0` is led by slot `ids[start - 1]` (`split_raw`); its
            // node is read only with a multi-node term.
            let lead_node = match (c, awake) {
                (0, _) | (_, None) => lead_node,
                (_, Some(awake)) if !awake.multi_node() => crate::pin::NO_NODE,
                (_, Some(awake)) => plan
                    .child(c)
                    .0
                    .checked_sub(1)
                    .and_then(|lead| ids.get(lead))
                    .map_or(crate::pin::NO_NODE, |&id| awake.node(id)),
            };
            let child = TeamExec {
                awake,
                ids: child_ids,
                policy,
                track: track.child(),
                over,
                lead_node,
                owner,
                map: TeamMap::Owned(OnceLock::new()),
                origin: parent.map(|parent| {
                    let (start, share) = plan.child(c);
                    TeamOrigin {
                        parent,
                        start,
                        share,
                    }
                }),
                // Child `c > 0` is led by slot `ids[start - 1]`.
                ws: ws.map(|w| crate::workspace::WsCtx {
                    lead_uid: match plan.child(c).0.checked_sub(1) {
                        Some(lead) if c > 0 => ids.get(lead).map_or(w.lead_uid, |&id| id + 1),
                        _ => w.lead_uid,
                    },
                    ..w
                }),
            };
            f(c, child);
        });
    }

    /// Rendezvous of every participant on its own thread.
    ///
    /// All participants are inside the section at the same time, so they
    /// are on distinct threads: this is the acknowledgement that precedes
    /// any user section. A member drops the placement of its previous reservation
    /// before the section (`awake::member_loop`); one that was placed in this
    /// reservation, or could not get its mask back then, does so here: this scope
    /// places nobody.
    pub(crate) fn acknowledge(&mut self) {
        self.unpin_section();
    }
}

/// Publishes `body` to `targets`, runs participant 0 on the calling thread,
/// joins every dispatched share, then re-raises the first panic.
///
/// The one implementation of a section: `TeamExec` and team-carrying `Exec`
/// tokens both dispatch through it.
pub(crate) fn section<B, S>(awake: Option<&Awake>, slot_of: &S, body: &B, geometry: Geometry)
where
    B: Fn(&Participant<'_>) + Sync,
    S: Fn(usize) -> usize + Sync,
{
    unsafe fn slot_call<S: Fn(usize) -> usize>(data: *const (), pos: usize) -> usize {
        // SAFETY: `data` is the `&S` passed to `section`, alive for the call.
        (*data.cast::<S>())(pos)
    }
    unsafe fn call<B: Fn(&Participant<'_>)>(data: *const (), sec: &Section, index: usize) {
        // SAFETY: `data` is the `&B` passed to `section`, alive for the call.
        let body = &*data.cast::<B>();
        body(&Participant {
            index,
            section: sec,
        });
    }
    let sec = Section::new(
        call::<B>,
        (body as *const B).cast(),
        slot_call::<S>,
        (slot_of as *const S).cast(),
        geometry,
        awake.map(|a| &a.waits),
        awake.map_or(0, |a| a.fanout(geometry.dispatched, slot_of)),
    );
    let dispatched = geometry.dispatched;
    let guard = JoinGuard(&sec);
    if dispatched > 0 {
        if let Some(awake) = awake {
            awake.publish(&sec);
        }
    }
    // SAFETY: `call::<B>` and `body` were paired just above.
    let own = catch_unwind(AssertUnwindSafe(|| unsafe { sec.call_here(0) }));
    if let Err(payload) = own {
        sec.fail(payload);
    }
    drop(guard); // every dispatched share has finished
    if let Some(payload) = sec.take_panic() {
        resume_unwind(payload);
    }
}

/// Runs `f(c, child_ids)` for every child of `plan` at once: child 0 on the
/// calling thread, child `c` on the first member of its index range.
pub(crate) fn split_raw<F>(awake: Option<&Awake>, ids: &[usize], plan: &Plan<'_>, over: bool, f: F)
where
    F: Fn(usize, &[usize]) + Sync,
{
    let body = |p: &Participant<'_>| {
        let c = p.index();
        let (start, size) = plan.child(c);
        f(c, &ids[start..start + size - 1]);
    };
    let n = plan.children();
    let geometry = Geometry {
        dispatched: n - 1,
        size: ids.len() + 1,
        over,
    };
    section(
        awake,
        &|pos| ids[plan.child(pos + 1).0 - 1],
        &body,
        geometry,
    );
}

/// Runs `f(k)` for `k in 0..participants` at once (leader is `k = 0`).
pub(crate) fn spread_raw<F>(
    awake: Option<&Awake>,
    ids: &[usize],
    participants: usize,
    over: bool,
    f: F,
) where
    F: Fn(usize) + Sync,
{
    let body = |p: &Participant<'_>| f(p.index());
    let geometry = Geometry {
        dispatched: participants - 1,
        size: participants,
        over,
    };
    section(awake, &|pos| ids[pos], &body, geometry);
}

impl fmt::Debug for TeamExec<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TeamExec")
            .field("size", &self.size())
            .field("policy", &self.policy)
            .finish()
    }
}
