//! The splittable placement token.

use crate::awake::Awake;
#[cfg(feature = "parallel")]
use crate::awake::LendGuard;
use crate::cost::{
    pays_at, section_cost, width_for_by, width_for_split_by, DispatchKind, SplitCost, TransferRate,
    WidthCosts,
};
use crate::domain_map::{serial_map, DomainKey, ParticipantPlace, Pin, Resolved};
use crate::error::{Error, Refused};
use crate::places::ProcBind;
use crate::policy::{WaitOverride, WaitPolicy};
use crate::pool::Pool;
use crate::reserve::LeaderGuard;
use crate::sched;
use crate::split;
use crate::team::{split_raw, spread_raw, Plan, TeamExec, TeamMap};
use crate::track::Track;
use core::fmt;
use core::num::NonZeroUsize;
use core::ops::Range;
use core::sync::atomic::{AtomicUsize, Ordering};
use core::time::Duration;
use std::sync::{Arc, OnceLock};

mod calibrate;

/// `budget` slots of a [`Pool`], or the calling thread alone.
///
/// An `Exec` is the only way kernels start parallel work. It is a *token*:
///
/// * It is neither `Clone` nor `Copy`, and every parallel entry consumes it, so
///   a kernel cannot run two phases at full width at the same time. Use
///   [`reborrow`](Exec::reborrow) to run several phases in sequence.
/// * Only [`Exec::new`] mints a token, and it needs the `&Pool`; a token never
///   hands its pool back out, so a kernel cannot mint a fresh full-budget token.
/// * [`fork`](Exec::fork) divides the budget among its tasks (shares differ by
///   at most one and sum to the budget), and [`fork_sized`](Exec::fork_sized)
///   hands out explicit shares that sum to at most the budget, so the number of
///   tasks running at once under one root token is at most its budget at every
///   nesting depth.
///
/// A parent waiting for its children keeps no slot.
///
/// # Placement
///
/// This section is about the `fork` variants and [`for_ranges`](Exec::for_ranges)
/// of a plain token (from [`Exec::new`]) and about [`external`](Exec::external)
/// on any token; the other entries of a token minted by a [`Team`](crate::Team)
/// dispatch on its reserved members instead, [`team`](Exec::team) places as its
/// own docs say, and a plain token's [`broadcast`] is the exception named below.
///
/// Serial, budget one, or one task: the work runs inline on the calling thread
/// and the scheduler is never called, so no global pool is started. The caller
/// is a worker of the pool: the work runs on the caller (the tasks as a join
/// tree there), nothing is installed. The caller is a plain thread: the pool is
/// entered once and the
/// caller sleeps until the tasks, which run on the target pool, have finished.
/// The caller is a worker of a different pool: it submits the work, which runs
/// on the target pool, and blocks without running its own pool's jobs until the
/// work has finished; this submission allocates one job, besides the amortized
/// blocks of Rayon's job queue. A plain token's [`broadcast`] (with budget
/// above one) is **not** covered by that non-stealing wait: it keeps Rayon's
/// stealing wait, so a caller that is a worker of another Rayon pool runs its
/// own pool's jobs on its stack while it waits, and repeated `broadcast`s from
/// pending jobs of that pool can nest until the stack overflows. (A
/// [`Team`](crate::Team) token's `broadcast` dispatches on its reserved members
/// instead and does not enter Rayon.)
///
/// **Work submitted from a worker of another pool — including via a plain
/// token's [`broadcast`] — must not wait, directly or through another thread
/// (`join`/`scope`/channel), for a job of the caller's own pool.** For
/// `fork`, `for_ranges`, and `external`, the caller runs none of its own pool's
/// jobs while it waits, so such a job runs only once another worker of that
/// pool is free, and if none becomes free, the call never returns; a job queued
/// for the waiting worker itself (one of a `broadcast`'s) never runs while the
/// call waits, even with other workers free. The same holds across pools: while
/// every worker of a pool waits in such calls, that pool runs none of its jobs,
/// so pools whose workers all enter each other at once (pool A's into B while
/// B's into A) never return. This is the price of a bounded stack: waiting
/// inside the scheduler instead runs the caller's own pool's jobs on its stack,
/// and when those jobs enter a pool themselves (an outer `par_iter` whose items
/// each make such a call), they nest until the stack overflows. Because a plain
/// token's [`broadcast`] keeps that stealing wait, callers on a foreign-pool
/// worker must obey the same precondition and must not drive plain-token
/// `broadcast`s from queued jobs of another Rayon pool.
///
/// [`PoolBuilder::build`](crate::PoolBuilder::build) on cached
/// (default-settings) workers also calls Rayon's `broadcast` once per build (on
/// Linux, to give each reused worker the building thread's CPU set). Its
/// internal affinity-reset closure never waits on a job of the caller's pool,
/// so it is exempted from the callback-deadlock rule above; however, it still
/// keeps Rayon's stealing wait when called from a foreign-pool worker, and
/// `build` is not a steady-state entry, so do not build default-settings pools
/// repeatedly inside queued jobs of another Rayon pool.
///
/// [`broadcast`]: Exec::broadcast
///
/// # Examples
///
/// ```
/// use std::sync::atomic::{AtomicUsize, Ordering};
/// use threadteam::{Exec, Pool};
///
/// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
/// let exec = Exec::new(&pool, 2)?;
/// let sum = AtomicUsize::new(0);
/// exec.for_ranges(100, 1.try_into().unwrap(), |r| {
///     sum.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
/// });
/// assert_eq!(sum.into_inner(), 4950);
/// # Ok::<(), threadteam::Error>(())
/// ```
///
/// A token cannot be duplicated:
///
/// ```compile_fail
/// fn needs_clone<T: Clone>() {}
/// needs_clone::<threadteam::Exec<'static>>();
/// ```
///
/// ```compile_fail
/// fn needs_copy<T: Copy>() {}
/// needs_copy::<threadteam::Exec<'static>>();
/// ```
///
/// ```compile_fail
/// let exec = threadteam::Exec::serial();
/// exec.fork(1, |_, _| {});
/// exec.fork(1, |_, _| {}); // `fork` consumed the token
/// ```
///
/// A child, or a reborrow of it, cannot outlive the fork:
///
/// ```compile_fail
/// use std::sync::Mutex;
/// let kept: Mutex<Option<threadteam::Exec<'_>>> = Mutex::new(None);
/// threadteam::Exec::serial().fork(1, |_, child| *kept.lock().unwrap() = Some(child));
/// ```
///
/// ```compile_fail
/// use std::sync::Mutex;
/// let kept: Mutex<Option<threadteam::Exec<'_>>> = Mutex::new(None);
/// threadteam::Exec::serial()
///     .fork(1, |_, mut child| *kept.lock().unwrap() = Some(child.reborrow()));
/// ```
#[must_use = "an Exec is a budget of execution slots; pass it to a kernel"]
pub struct Exec<'p> {
    pool: Option<&'p Pool>,
    budget: NonZeroUsize,
    /// Produced by `fork` (directly or through `reborrow`).
    child: bool,
    track: Track,
    /// Authority over reserved members, for tokens minted from a [`Team`](crate::Team).
    team: Option<TeamAuth<'p>>,
    /// Held by the root token of a `Team`: one leader at a time.
    _leader: Option<LeaderGuard<'p>>,
    /// The `proc_bind` clause of this region ([`Exec::proc_bind`]); `None`
    /// takes the pool's entry for the region's level. The region's map reads
    /// it; `fork`, `fork_sized` and [`TeamExec::split`] take the pool's entry
    /// for the next level for their children (threadteam-rs#88).
    proc_bind: Option<ProcBind>,
    /// The resolved placement of this region ([`Exec::places`]), looked up
    /// on the first read (or the first `fork`). Shared by `reborrow`; emptied
    /// by a narrowing `limit` and by `proc_bind`, which change its inputs.
    map: OnceLock<Arc<Resolved>>,
    /// The parent placement of a child of `fork` or `fork_sized`, and the
    /// participants of the parent this child took; `None` at the outermost
    /// level.
    origin: Option<Origin<'p>>,
}

/// Where a child region sits in its parent's placement: the parent's resolved
/// placement and the participants `start..start + share` the child took.
#[derive(Clone, Copy)]
pub(crate) struct Origin<'p> {
    pub(crate) parent: &'p Resolved,
    pub(crate) start: usize,
    pub(crate) share: usize,
}

/// The reserved members a token may dispatch to; `ids.len() + 1 == budget`.
#[derive(Clone, Copy)]
pub(crate) struct TeamAuth<'p> {
    pub(crate) awake: &'p Awake,
    pub(crate) ids: &'p [usize],
    pub(crate) policy: WaitPolicy,
    /// The root scope of the token is oversubscribed (see [`TeamExec`]).
    /// Fixed when the root token is minted and carried into `reborrow`,
    /// `limit`, `fork` children and every section.
    pub(crate) over: bool,
    /// The `Team`'s placement (`pin::TeamHome`), fixed when the team was made and
    /// read before each section and scope to check that the leader is home
    /// (`pin::home_pin`). `None` on a child that a member leads, whose leader must
    /// keep the CPU its own share was given.
    pub(crate) placement: Option<&'p crate::pin::TeamHome>,
    /// The NUMA node of the leader of a token whose `placement` is `None` (a
    /// child that a member leads): that member's recorded node, captured when
    /// the child is made (`pin::NO_NODE` if unknown). A token with a
    /// `placement` reads its leader's node from the home instead, which a later
    /// whole-team scope may move.
    pub(crate) lead_node: u16,
    /// The owner the leader's pin is recorded under (`pin::Owner`): the `Team`'s, or
    /// `pin::NO_OWNER` for a token over a plain reservation.
    pub(crate) owner: crate::pin::Owner,
    /// The team's workspace and this region's leader in it (`None` off a
    /// [`Team`](crate::Team)).
    pub(crate) ws: Option<crate::workspace::WsCtx<'p>>,
    /// The team of an exclusive root ([`Team::exec_mut`](crate::Team::exec_mut))
    /// whose setup is deferred: `over` above is a placeholder until
    /// the first multi-participant entry of the root or of a token derived from
    /// it sets the root up ([`Exec::activate`]), which fills it in. `None` on
    /// a shared root (set up at mint), on a plain token's scope, and on every
    /// token made by a multi-participant entry, which carries the filled values.
    pub(crate) lazy: Option<&'p crate::reserve::TeamCore>,
}

impl TeamAuth<'_> {
    /// The node of this token's leader ([`TeamAuth::lead_node`]).
    pub(crate) fn lead(&self) -> u16 {
        match self.placement {
            Some(home) => home
                .home()
                .checked_sub(1)
                .map_or(crate::pin::NO_NODE, crate::pin::node_of),
            None => self.lead_node,
        }
    }

    /// The node count this token's sections are priced at
    /// ([`Awake::team_nodes`](crate::awake::Awake::team_nodes)).
    fn nodes(&self) -> NonZeroUsize {
        self.awake.team_nodes(|| self.lead(), self.ids)
    }
}

impl Exec<'static> {
    /// A token that runs everything inline on the calling thread.
    ///
    /// It never touches a scheduler, so using it cannot start any pool.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::Exec;
    ///
    /// let exec = Exec::serial();
    /// assert!(exec.is_serial());
    /// let here = std::thread::current().id();
    /// exec.fork(3, |_, _| assert_eq!(std::thread::current().id(), here));
    /// ```
    pub const fn serial() -> Exec<'static> {
        Exec {
            pool: None,
            budget: NonZeroUsize::MIN,
            child: false,
            track: Track::NONE,
            team: None,
            _leader: None,
            proc_bind: None,
            map: OnceLock::new(),
            origin: None,
        }
    }
}

impl<'p> Exec<'p> {
    /// A token of `budget` slots of `pool`, clamped to the pool's width.
    ///
    /// This is the only place a budget is clamped.
    ///
    /// # Errors
    ///
    /// [`Error::ZeroBudget`] when `budget` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Error, Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let exec = Exec::new(&pool, 64)?;
    /// assert_eq!(exec.budget(), pool.width());
    /// assert_eq!(Exec::new(&pool, 0).unwrap_err(), Error::ZeroBudget);
    /// # Ok::<(), Error>(())
    /// ```
    pub fn new(pool: &'p Pool, budget: usize) -> Result<Exec<'p>, Error> {
        let budget = NonZeroUsize::new(budget).ok_or(Error::ZeroBudget)?;
        Ok(Exec {
            pool: Some(pool),
            budget: budget.min(pool.width()),
            child: false,
            track: Track::root(),
            team: None,
            _leader: None,
            proc_bind: None,
            map: OnceLock::new(),
            origin: None,
        })
    }

    /// A root token of a [`Team`](crate::Team): `budget` is already clamped and
    /// `ids.len() + 1 == budget`.
    /// `active`: the root was set up at mint (the shared path), which counts as
    /// its activation (`ledger::team_activations`).
    pub(crate) fn from_team(
        pool: &'p Pool,
        auth: TeamAuth<'p>,
        guard: LeaderGuard<'p>,
        active: bool,
    ) -> Exec<'p> {
        let track = Track::root();
        if active {
            track.note_activation();
        }
        Exec {
            pool: Some(pool),
            budget: NonZeroUsize::new(auth.ids.len() + 1).unwrap_or(NonZeroUsize::MIN),
            child: false,
            track,
            team: Some(auth),
            _leader: Some(guard),
            proc_bind: None,
            map: OnceLock::new(),
            origin: None,
        }
    }

    /// The team authority `t` of this token for an entry with two or more
    /// participants: an exclusive root ([`Team::exec_mut`](crate::Team::exec_mut))
    /// that was not set up yet is set up now, once for the root and every token
    /// derived from it, and the returned authority carries its
    /// pressure. Any other authority is returned as it is.
    #[inline]
    fn activate(&self, t: TeamAuth<'p>) -> TeamAuth<'p> {
        match t.lazy {
            None => t,
            Some(team) => {
                let active = team.activation(|| self.track.note_activation());
                TeamAuth {
                    over: active.over.load(Ordering::Relaxed),
                    lazy: None,
                    ..t
                }
            }
        }
    }

    /// The check, before a section or scope of team authority `t`, that the calling
    /// thread is on its CPU: the leader of the team by `pin::home_pin`, a member that
    /// leads a child by `sched::settle_worker`.
    fn leader_home(&self, t: TeamAuth<'_>) -> Option<crate::pin::LeaderPin> {
        if let (None, Some(pool)) = (t.placement, self.pool) {
            sched::settle_worker(pool);
        }
        crate::pin::home_pin(placement_home(t), t.owner)
    }

    /// The number of slots this token stands for.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(threadteam::Exec::serial().budget().get(), 1);
    /// ```
    pub fn budget(&self) -> NonZeroUsize {
        self.budget
    }

    /// The cost of one parallel section of `width` participants started now on
    /// this token: the steady state (sections back to back, shares that carry
    /// work). [`Duration::MAX`] when no section is possible: a serial token, or
    /// `width < 2`. `width` is clamped to the budget.
    ///
    /// The kind of token is decided at call time:
    ///
    /// * the token has team authority (it comes from a [`Team`](crate::Team), or
    ///   is a child of such a token): [`DispatchKind::Team`];
    /// * a plain token whose caller is a worker of its pool:
    ///   [`DispatchKind::InPool`];
    /// * a plain token whose caller is outside the pool: [`DispatchKind::Outside`].
    ///
    /// A team token whose row has a multi-node term
    /// ([`WidthCosts::with_multi_node`](crate::WidthCosts::with_multi_node)) is
    /// priced at the NUMA nodes its leader and members were pinned onto by the
    /// last root scope that placed the team (under the pool's
    /// [`ProcBind`](crate::ProcBind), inside the caller's mask): two or
    /// more nodes add the term at every width. A team this crate did not place
    /// (pinning off or skipped, a platform without CPU sets, a host that reports
    /// no nodes) and a plain token are priced at one node. With no term
    /// installed, the default, nothing is read.
    ///
    /// **Deferred (threadteam-rs#88 §6):** the approved API prices width `k` at
    /// the node span of the first `k` participants the region's placement
    /// selects ([`places`](Exec::places)), `Auto` through the value it resolves
    /// to. That is not implemented yet: a team token is still priced at the
    /// span of the whole team's last placement, at every width, and a plain
    /// token at one node, as before #88. The signatures do not change when it
    /// lands; the numbers will.
    ///
    /// The numbers come from the pool's [`DispatchCosts`](crate::DispatchCosts) (see
    /// [`PoolBuilder::dispatch_costs`](crate::PoolBuilder::dispatch_costs)), with
    /// the team row a [`calibrate_dispatch_costs`](Self::calibrate_dispatch_costs)
    /// on any token of the pool installed (team tokens only; the plain kinds are
    /// not calibrated), read once per call. The
    /// call allocates nothing and reads no thread-local state of this crate.
    /// The answer depends on the calling thread, so ask it on the thread that
    /// will dispatch.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use std::time::Duration;
    /// use threadteam::Exec;
    ///
    /// let two = NonZeroUsize::new(2).unwrap();
    /// assert_eq!(Exec::serial().dispatch_cost(two), Duration::MAX);
    /// ```
    pub fn dispatch_cost(&self, width: NonZeroUsize) -> Duration {
        let width = width.min(self.budget);
        if width.get() < 2 {
            return Duration::MAX;
        }
        section_cost(self.priced(), width)
    }

    /// The row and node count this token's sections are priced at, read once
    /// per decision so that a search over widths never mixes the row before
    /// and after a calibration: the pool's effective team row for a token with
    /// team authority, the in-pool or outside row (at one node) for a plain
    /// token, nothing for a serial one.
    pub(crate) fn priced(&self) -> Option<(&'p WidthCosts, NonZeroUsize)> {
        self.row().map(|row| (row, self.nodes()))
    }

    /// The effective row of [`priced`](Self::priced), without the node count:
    /// one snapshot, the calibrated team row when one is installed.
    fn row(&self) -> Option<&'p WidthCosts> {
        match (self.team, self.pool) {
            (Some(t), _) => Some(t.awake.team_row()),
            (None, Some(pool)) => {
                let kind = if sched::in_pool(pool) {
                    DispatchKind::InPool
                } else {
                    DispatchKind::Outside
                };
                Some(pool.awake.row(kind))
            }
            (None, None) => None,
        }
    }

    /// The node count of [`priced`](Self::priced): the team's last placement
    /// for a token with team authority, one node otherwise.
    fn nodes(&self) -> NonZeroUsize {
        self.team.map_or(NonZeroUsize::MIN, |t| t.nodes())
    }

    /// The row of a width search that can pay at some width, with its node
    /// count; `None` when no width in `2..=budget` pays `estimate` over
    /// `sections` sections (the row's cached minimum does not), before any
    /// node or width is read.
    fn priced_if_any_pays(
        &self,
        estimate: Duration,
        sections: u32,
    ) -> Option<(&'p WidthCosts, NonZeroUsize)> {
        let row = self.row()?;
        if !pays_at(estimate, sections, row.min()) {
            return None;
        }
        Some((row, self.nodes()))
    }

    /// Whether some parallel width *may* pay for a region of serial time
    /// `estimate` that opens at least `min_sections` sections on this token.
    ///
    /// `false` guarantees that [`pays`](Self::pays) is false at every width in
    /// `2..=budget` and for every section count `>= min_sections`, so the
    /// caller can take its serial path without a width search; `true` leaves
    /// the decision to the caller (a [`width_for`](Self::width_for) or
    /// [`pays`](Self::pays) at the widths it considers). It is
    /// [`pays_at`]`(estimate, min_sections, row.min())` on the token's
    /// effective dispatch row (the one [`dispatch_cost`](Self::dispatch_cost)
    /// reads, calibrated or not), whose [`WidthCosts::min`] is a lower bound
    /// over every width and node count. So `min_sections == 0` is `true`
    /// (nothing to dispatch always pays) except on a serial token, which is
    /// always `false`.
    ///
    /// O(1): no width, member or node is enumerated, nothing allocates, and
    /// the call never sets up a [`Team`](crate::Team) root
    /// ([`Team::exec_mut`](crate::Team::exec_mut)). Like `dispatch_cost`, a
    /// plain token's answer depends on the calling thread.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use threadteam::{DispatchCosts, Exec, Pool, WidthCosts};
    ///
    /// assert!(!Exec::serial().may_pay(Duration::from_secs(1), 0));
    /// let us = Duration::from_micros;
    /// let costs = DispatchCosts::new(
    ///     WidthCosts::flat(us(2)),
    ///     WidthCosts::flat(us(2)),
    ///     WidthCosts::flat(us(2)),
    /// );
    /// let pool = Pool::builder().threads(2).dispatch_costs(costs).build()?;
    /// let exec = Exec::new(&pool, 2)?;
    /// if !exec.is_serial() {
    ///     assert!(!exec.may_pay(us(5), 1)); // below 3 * 2 us at every width
    ///     assert!(exec.may_pay(us(6), 1));
    ///     assert!(exec.may_pay(Duration::ZERO, 0));
    /// }
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn may_pay(&self, estimate: Duration, min_sections: u32) -> bool {
        if self.budget.get() < 2 {
            return false;
        }
        self.row()
            .is_some_and(|row| pays_at(estimate, min_sections, row.min()))
    }

    /// Whether a region of serial time `estimate` that opens `sections` parallel
    /// sections of `width` participants pays on this token: `estimate >=
    /// PAYS * sections * dispatch_cost(width)` (see [`pays_at`]). False for a
    /// serial token.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use threadteam::Exec;
    ///
    /// let two = 2.try_into().unwrap();
    /// assert!(!Exec::serial().pays(Duration::from_secs(1), 1, two));
    /// ```
    pub fn pays(&self, estimate: Duration, sections: u32, width: NonZeroUsize) -> bool {
        pays_at(estimate, sections, self.dispatch_cost(width))
    }

    /// The width in `1..=budget` that minimises `sections * D(k) + estimate / k`
    /// for this token, counting only widths at which the region
    /// [`pays`](Self::pays); 1 when none does (see [`width_for_by`]). `D(k)` is
    /// [`dispatch_cost`](Self::dispatch_cost), whose pricing by the placement's
    /// first `k` participants (#88 §6) is deferred.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use threadteam::Exec;
    ///
    /// assert_eq!(Exec::serial().width_for(Duration::from_secs(1), 1).get(), 1);
    /// ```
    pub fn width_for(&self, estimate: Duration, sections: u32) -> NonZeroUsize {
        if self.budget.get() < 2 {
            return NonZeroUsize::MIN;
        }
        // No width pays below the row's minimum: 1, as the scan would return.
        let Some(priced) = self.priced_if_any_pays(estimate, sections) else {
            return NonZeroUsize::MIN;
        };
        width_for_by(estimate, sections, self.budget, |k| {
            crate::probe::hit(crate::probe::Probe::Width);
            section_cost(Some(priced), k.min(self.budget))
        })
    }

    /// [`width_for`](Self::width_for) with the transfer term of a section whose
    /// shares read data this thread has just produced: the width in
    /// `1..=budget` that minimises
    /// `sections * D(k) + estimate / k + moved(k) / rate`, where `rate` is
    /// [`TransferRate::host_default`] (see [`width_for_split_by`]).
    ///
    /// Use it where the caller knows the bytes it wrote just before the region.
    /// A region whose input is not caller-resident passes
    /// `resident_bytes: 0` and gets [`width_for`](Self::width_for) exactly.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use threadteam::{Exec, SplitCost};
    ///
    /// let split = SplitCost {
    ///     estimate: Duration::from_secs(1),
    ///     sections: 1,
    ///     resident_bytes: 1 << 20,
    /// };
    /// assert_eq!(Exec::serial().width_for_split(split).get(), 1);
    /// ```
    pub fn width_for_split(&self, split: SplitCost) -> NonZeroUsize {
        if self.budget.get() < 2 {
            return NonZeroUsize::MIN;
        }
        // No width pays below the row's minimum, whatever it moves: 1, as the
        // scan would return.
        let Some(priced) = self.priced_if_any_pays(split.estimate, split.sections) else {
            return NonZeroUsize::MIN;
        };
        width_for_split_by(
            split,
            self.budget,
            |k| {
                crate::probe::hit(crate::probe::Probe::Width);
                section_cost(Some(priced), k.min(self.budget))
            },
            TransferRate::host_default(),
        )
    }

    /// Whether no parallelism is possible: the budget is one slot.
    ///
    /// Kernels use this to take their serial path directly.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(threadteam::Exec::serial().is_serial());
    /// ```
    pub fn is_serial(&self) -> bool {
        self.budget.get() == 1
    }

    /// Whether this token carries team authority: it was minted by a
    /// [`Team`](crate::Team) or is a child of such a token. Its sections are team
    /// sections ([`DispatchKind::Team`]) and [`team`](Exec::team) returns the
    /// carried (sub)team at once, without acquisition, so a consumer that wants a
    /// [`TeamExec`] (faer's `Par::Team`) asks this first and keeps
    /// [`external`](Exec::external) for plain tokens, whose `team` would reserve
    /// members.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool};
    ///
    /// assert!(!Exec::serial().carries_team());
    /// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// assert!(!Exec::new(&pool, 2)?.carries_team());
    /// if let Ok(team) = pool.into_team(2) {
    ///     assert!(team.exec(2).carries_team());
    /// }
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn carries_team(&self) -> bool {
        self.team.is_some()
    }

    /// Narrows the token to at most `max` slots.
    ///
    /// The result has budget `min(budget, max)` and the same pool; the dropped
    /// slots are simply not used, so slots are conserved. Callers narrow before
    /// [`broadcast`](Exec::broadcast) or [`external`](Exec::external) to match a team size chosen
    /// by their own work model. Co-scheduling eligibility is unchanged by
    /// `limit`: a root token stays eligible for `broadcast`, a child produced by
    /// [`fork`](Exec::fork) stays ineligible.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(4).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let exec = Exec::new(&pool, 4)?.limit(NonZeroUsize::new(2).unwrap());
    /// assert!(exec.budget().get() <= 2);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn limit(self, max: NonZeroUsize) -> Exec<'p> {
        let budget = self.budget.min(max);
        let map = if budget == self.budget {
            self.map
        } else {
            OnceLock::new()
        };
        Exec {
            budget,
            map,
            team: self.team.map(|t| TeamAuth {
                ids: &t.ids[..budget.get() - 1],
                ..t
            }),
            ..self
        }
    }

    /// The `proc_bind` clause for this one region: it replaces the entry of
    /// [`PoolBuilder::proc_bind`](crate::PoolBuilder::proc_bind) this region's
    /// level would otherwise take, and the levels below keep the pool's list.
    /// Consuming, like [`limit`](Exec::limit), so it also sets the policy of a
    /// scope the token opens. A [`reborrow`](Exec::reborrow) keeps the clause;
    /// the children of [`fork`](Exec::fork) do not.
    ///
    /// The clause drives the place map ([`Exec::places`]) and the CPUs a root
    /// team scope of this token pins its members to; it replaces the pool's
    /// level-0 entry of
    /// [`PoolBuilder::proc_bind`](crate::PoolBuilder::proc_bind) for that scope
    /// (`Unpinned` unpins the members, any other value pins them even on a
    /// pool whose first entry is `Unpinned`).
    ///
    /// On a token of a [`Team`](crate::Team) the clause moves nobody: the team
    /// placed its participants when it was made, and [`places`](Exec::places) keeps
    /// reporting that placement. Build the pool with the clause the team shall have.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool, ProcBind};
    ///
    /// let pool = Pool::builder().threads(2).build()?;
    /// let exec = Exec::new(&pool, 2)?.proc_bind(ProcBind::Close);
    /// exec.fork(2, |_, _| {});
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn proc_bind(self, proc_bind: ProcBind) -> Exec<'p> {
        Exec {
            proc_bind: Some(proc_bind),
            map: OnceLock::new(),
            ..self
        }
    }

    /// The `proc_bind` clause set on this region by [`Exec::proc_bind`].
    // Read by the tests only until placement reads the clause (#88).
    #[cfg_attr(not(all(test, feature = "parallel")), allow(dead_code))]
    pub(crate) fn proc_bind_clause(&self) -> Option<ProcBind> {
        self.proc_bind
    }

    /// The place of every participant of this region, in participant order;
    /// `len() == budget()` (v1 specification §3.3).
    ///
    /// The map says where the region's participants are pinned. It is
    /// resolved on the first read (or the first [`fork`](Exec::fork)) by the
    /// same function a root team scope pins its members by: over the calling
    /// thread's affinity mask `S`, the pool's [`Topology`](crate::Topology),
    /// the first entry of [`Pool::places`], and the region's `proc_bind`
    /// clause ([`Exec::proc_bind`], else the pool's first entry;
    /// [`ProcBind::Auto`] reports the value it resolves to, [`ProcBind::Primary`]
    /// reports `Close`, as it is pinned). Resolutions are cached in the pool,
    /// so the first read of a fresh token allocates nothing once the same
    /// inputs have been seen; later reads are a field access.
    ///
    /// * A token of a [`Team`](crate::Team) reports where the team's members
    ///   were pinned when the team was made, its first `budget()` participants;
    ///   its `proc_bind` clause changes nothing.
    /// * A token of a plain pool reports what a root team scope it opens here
    ///   pins (its `fork` and `for_ranges` tasks run on pool workers it does
    ///   not pin, and wait when none is left: see "When no worker is left"
    ///   in [`fork`](Exec::fork)).
    /// * The children of [`fork`](Exec::fork) and
    ///   [`fork_sized`](Exec::fork_sized) report the places their members
    ///   inherited from the parent (their slice of the parent's participants,
    ///   with `domains()`, `domain_rank` and `domain_width` over the child's
    ///   participants). A child re-binds no thread.
    /// * A region placed nowhere (pinning off, a mask or a place with fewer
    ///   CPUs than participants, one participant at the outermost level, a
    ///   serial token, off Linux) reports one domain,
    ///   [`DomainKey::UNKNOWN`], with `domain_rank = p` and
    ///   `domain_width = budget()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool, ProcBind};
    ///
    /// let pool = Pool::builder().threads(2).build()?;
    /// let exec = Exec::new(&pool, 2)?.proc_bind(ProcBind::Unpinned);
    /// assert_eq!(exec.places().len(), exec.budget().get());
    /// assert_eq!(exec.domains(), &[threadteam::DomainKey::UNKNOWN]);
    /// assert_eq!(Exec::serial().place(0).unwrap().domain_width, 1);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn places(&self) -> &[ParticipantPlace] {
        self.resolved().places()
    }

    /// The place of participant `p`; `None` when `p >= budget()`. See
    /// [`places`](Exec::places).
    pub fn place(&self, p: usize) -> Option<ParticipantPlace> {
        self.places().get(p).copied()
    }

    /// The region's distinct domains, in order of first appearance in
    /// participant order; never empty (a region placed nowhere has
    /// [`DomainKey::UNKNOWN`]). Kernels index per-domain storage by position
    /// here. See [`places`](Exec::places).
    pub fn domains(&self) -> &[DomainKey] {
        self.resolved().domains()
    }

    /// The index of participant `p`'s domain in [`domains`](Exec::domains);
    /// `None` when `p >= budget()`.
    pub fn domain_index(&self, p: usize) -> Option<usize> {
        self.resolved().domain_index(p)
    }

    /// This region's resolved placement, looked up once.
    fn resolved(&self) -> &Arc<Resolved> {
        self.map.get_or_init(|| self.resolve())
    }

    /// The pin of a region of one participant that runs inline on the calling
    /// thread under an explicit CPU set (`PoolBuilder::cpus`): the caller is on
    /// the CPU the region's map names until the guard drops, which gives its own
    /// mask back. `None` without a set, for a child (it selects what its parent
    /// placed), for a wider region, or when the leader's mask holds none of the
    /// set. `None` too for a token of a [`Team`](crate::Team): nothing but making
    /// the team pins anybody, and a team of one pins nobody (threadteam-rs#154).
    fn inline_pin(&self) -> Option<crate::pin::LeaderPin> {
        let pool = self.pool?;
        if self.budget.get() != 1 || self.child || self.origin.is_some() || self.team.is_some() {
            return None;
        }
        if !pool.awake.placer.has_cpus() {
            return None;
        }
        match self.resolved().pin() {
            Pin::Cpus(cpus) => crate::pin::inline_pin(usize::from(*cpus.first()?)),
            _ => None,
        }
    }

    /// Looks this region's placement up (see [`places`](Exec::places)).
    fn resolve(&self) -> Arc<Resolved> {
        let width = self.budget.get();
        let Some(pool) = self.pool else {
            return serial_map();
        };
        let placer = &pool.awake.placer;
        if let Some(o) = &self.origin {
            let base = placer.child(o.parent, o.start, o.share);
            return if width == o.share {
                base
            } else {
                placer.prefix(&base, width)
            };
        }
        if let Some(home) = self.team.and_then(|t| t.placement) {
            // A `Team` token: the participants are where the team put them when it
            // was made. A team that placed nobody (a team of one is one) does not
            // know where they are.
            return match home.map() {
                Some(placed) => placer.prefix(&placed, width),
                None => placer.unknown(width),
            };
        }
        let bind = self.proc_bind.unwrap_or_else(|| placer.bind(0));
        if bind == ProcBind::Unpinned || (width < 2 && !placer.has_cpus()) {
            return placer.unknown(width);
        }
        placer.root(crate::pin::region_mask().as_ref(), bind, width)
    }

    /// Resolves this outermost region over the explicit mask `cpus` (OS ids)
    /// instead of the calling thread's, for tests that place a synthetic
    /// machine.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn placed_on(self, cpus: &[usize]) -> Exec<'p> {
        if let Some(pool) = self.pool {
            let placer = &pool.awake.placer;
            let bind = self.proc_bind.unwrap_or_else(|| placer.bind(0));
            let _ = self.map.set(placer.root_on(cpus, bind, self.budget.get()));
        }
        self
    }

    /// The nesting level, partition (places of that level) and parent place
    /// this region inherited from its parent; `None` at the outermost level.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn inherited(&self) -> Option<(usize, crate::places::Partition, usize)> {
        self.resolved().inherited()
    }

    /// A token with the same pool and budget, borrowed from `self`.
    ///
    /// Parallel entries consume the token, but a kernel often runs several
    /// parallel phases in sequence. Each phase takes a reborrow. The parent is
    /// exclusively borrowed and unusable while the child lives, so the slots are
    /// held by one token at a time: this conserves slots exactly as handing the
    /// token over would.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::Exec;
    ///
    /// let mut exec = Exec::serial();
    /// exec.reborrow().fork(2, |_, _| {});
    /// exec.reborrow().fork(2, |_, _| {});
    /// exec.fork(2, |_, _| {});
    /// ```
    pub fn reborrow(&mut self) -> Exec<'_> {
        Exec {
            pool: self.pool,
            budget: self.budget,
            child: self.child,
            track: self.track.alias(),
            team: self.team,
            _leader: None,
            proc_bind: self.proc_bind,
            map: self.map.clone(),
            origin: self.origin,
        }
    }

    /// Runs `jobs` jobs on `min(jobs, budget)` tasks; job `i` gets a child token.
    ///
    /// The budget is split into one share per task, shares differing by at most
    /// one and summing to the budget. A job's child token carries its task's
    /// share and may be passed to any kernel, which can `fork` again inside it.
    /// When `jobs` exceeds the budget the tasks take job indices from a shared
    /// counter, so the load balances; otherwise job `i` runs on task `i`.
    ///
    /// One task, a serial token, or `jobs <= 1` runs inline on the calling
    /// thread without any scheduler call. Returns when every job has finished.
    ///
    /// # When no worker is left
    ///
    /// On a plain token the tasks need a worker that no team holds. Two reservations
    /// can hold all workers of a pool between them, and a worker that the system refuses
    /// its own affinity mask when its reservation ends stays out of Rayon until it gets
    /// it ([`Refused::Unavailable`]). If that leaves no worker, this call waits until the
    /// worker has its mask or the other reservation ends. **The leader of that other
    /// reservation must not make the call then: it waits for itself,** for as long as the
    /// mask is refused. The same holds for [`for_ranges`](Exec::for_ranges) and
    /// [`external`](Exec::external) on a plain token. Avoid it with teams that leave a
    /// worker of the pool free between them, or split the token of the team
    /// ([`TeamExec`]) instead of a plain one.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::atomic::{AtomicUsize, Ordering};
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let hits: Vec<AtomicUsize> = (0..5).map(|_| AtomicUsize::new(0)).collect();
    /// Exec::new(&pool, 2)?.fork(5, |i, _child| {
    ///     hits[i].fetch_add(1, Ordering::Relaxed);
    /// });
    /// assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn fork<F>(self, jobs: usize, f: F)
    where
        F: Fn(usize, Exec<'_>) + Sync,
    {
        if jobs == 0 {
            return;
        }
        let size = self.budget.get();
        let plan = Plan::Even {
            size,
            children: jobs.min(size),
        };
        self.fork_plan(&plan, jobs, f);
    }

    /// Runs one child per entry of `shares`; child `i` gets a token of exactly
    /// `shares[i]` slots.
    ///
    /// For work of uneven size: give a large item several slots and the small
    /// ones one slot each. Child `i` always runs job `i` (there is no shared
    /// counter), and join, panic propagation and placement are those of
    /// [`fork`](Exec::fork), which is the even special case of this call.
    /// One child, or a serial token, runs inline on the calling thread without
    /// any scheduler call. An empty `shares` does nothing. Returns when every
    /// child has finished.
    ///
    /// **Leftover slots.** When the shares sum to less than the budget, the
    /// remaining slots are given to no child and stay idle for the call: no
    /// task runs on them and, on a team token, their reserved members stay
    /// parked. They remain the parent's: fork through
    /// [`reborrow`](Exec::reborrow) and the parent token has its full budget
    /// again after the join.
    ///
    /// # Errors
    ///
    /// Nothing runs and the token is consumed when
    ///
    /// * a share is zero: [`Error::ZeroBudget`];
    /// * the shares sum to more than the budget:
    ///   [`Error::SharesExceedBudget`], naming the budget and the sum. Shares
    ///   are never clamped.
    ///
    /// # Panics
    ///
    /// Re-raises a panic from any child after every child has finished.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Error, Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(4).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let mut exec = Exec::new(&pool, 4)?;
    /// let budget = exec.budget().get(); // 1 without the `parallel` feature
    /// if budget == 4 {
    ///     // One large item on three slots, one small item on the last slot.
    ///     exec.reborrow().fork_sized(&[3, 1], |i, child| {
    ///         assert_eq!(child.budget().get(), [3, 1][i]);
    ///     })?;
    /// }
    /// let err = exec.fork_sized(&[budget, 1], |_, _| {}).unwrap_err();
    /// assert_eq!(err, Error::SharesExceedBudget { budget, sum: budget + 1 });
    /// # Ok::<(), Error>(())
    /// ```
    pub fn fork_sized<F>(self, shares: &[usize], f: F) -> Result<(), Error>
    where
        F: Fn(usize, Exec<'_>) + Sync,
    {
        if shares.contains(&0) {
            return Err(Error::ZeroBudget);
        }
        let budget = self.budget.get();
        let sum = shares.iter().fold(0usize, |a, &s| a.saturating_add(s));
        if sum > budget {
            return Err(Error::SharesExceedBudget { budget, sum });
        }
        if !shares.is_empty() {
            self.fork_plan(&Plan::Sizes(shares), shares.len(), f);
        }
        Ok(())
    }

    /// [`fork_sized`](Exec::fork_sized) where child `i` also gets exclusive
    /// `&mut` access to `slots[i]`, its own state (a cursor, scratch, an error
    /// slot), with no lock.
    ///
    /// `slots` stays exclusively borrowed by the call; each child derives its
    /// own `&mut slots[i]` from its index right before calling `f`, and
    /// `fork_sized` runs each index exactly once, so no two children ever
    /// hold the same slot. The borrow of `slots` ends when every child has
    /// joined: while the call runs, neither a sibling nor the caller can reach
    /// slot `i`, and the reference a child receives cannot outlive its call
    /// (see `docs/design/placement.md`). Splitting,
    /// placement, join, panic propagation and the share checks are those of
    /// `fork_sized`, which this call goes through.
    ///
    /// # Errors
    ///
    /// Nothing runs, no slot is touched and the token is consumed when
    ///
    /// * `shares.len() != slots.len()`: [`Error::SlotsMismatch`], naming both
    ///   counts (no slot is silently left out);
    /// * otherwise, as [`fork_sized`](Exec::fork_sized): a zero share is
    ///   [`Error::ZeroBudget`], shares summing past the budget are
    ///   [`Error::SharesExceedBudget`].
    ///
    /// # Panics
    ///
    /// Re-raises a panic from any child after every child has finished, as
    /// `fork_sized` does. By then the borrow of `slots` has ended, so a caller
    /// that catches the panic can use every slot again. Each slot holds a valid
    /// `S`: a child's slot holds what the child last wrote, which after a panic
    /// in child `i` may be the middle of an update to slot `i` that the child
    /// did not finish (nothing is rolled back; validity, not consistency, is
    /// what unwinding guarantees, hence the `AssertUnwindSafe` a catching
    /// caller writes).
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Error, Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(4).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let exec = Exec::new(&pool, 4)?;
    /// let shares: &[usize] = if exec.budget().get() == 4 { &[3, 1] } else { &[1] };
    /// // One cursor per child, advanced without a lock.
    /// let mut cursors = vec![0usize; shares.len()];
    /// exec.fork_sized_slots(shares, &mut cursors, |i, cursor, child| {
    ///     *cursor += 10 * (i + 1) + child.budget().get();
    /// })?;
    /// assert_eq!(cursors[0], 10 + shares[0]);
    ///
    /// let err = Exec::serial().fork_sized_slots(&[1], &mut cursors[..0], |_, _, _| {});
    /// assert_eq!(err.unwrap_err(), Error::SlotsMismatch { shares: 1, slots: 0 });
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// A slot reference cannot escape its child:
    ///
    /// ```compile_fail
    /// use std::sync::Mutex;
    /// let mut slots = [0u32];
    /// let kept: Mutex<Option<&mut u32>> = Mutex::new(None);
    /// threadteam::Exec::serial()
    ///     .fork_sized_slots(&[1], &mut slots, |_, slot, _| *kept.lock().unwrap() = Some(slot))
    ///     .unwrap();
    /// ```
    pub fn fork_sized_slots<S, F>(
        self,
        shares: &[usize],
        slots: &mut [S],
        f: F,
    ) -> Result<(), Error>
    where
        S: Send,
        F: Fn(usize, &mut S, Exec<'_>) + Sync,
    {
        if shares.len() != slots.len() {
            return Err(Error::SlotsMismatch {
                shares: shares.len(),
                slots: slots.len(),
            });
        }
        let base = SlotBase(slots.as_mut_ptr());
        self.fork_sized(shares, |i, child| {
            // SAFETY: the slice is not pre-split; this child derives its own
            // element from its index here, right before `f`. Exclusivity rests
            // on `fork_sized` dispatching each `i in 0..shares.len()` exactly
            // once (`fork_plan` with as many jobs as tasks, no shared counter)
            // and on `shares.len() == slots.len()`: `i` is in bounds and no two
            // live references name the same element.
            // `slots` stays exclusively borrowed by this call, and
            // `fork_sized` returns or unwinds only after every child has
            // finished, so the pointee outlives every reference made here; the
            // reference is handed to `f` for one call and its higher-ranked
            // lifetime keeps it from escaping. Safe callers reach this only
            // through the checks above.
            let slot = unsafe { &mut *base.at(i) };
            f(i, slot, child);
        })
    }

    /// The one splitter of `fork` and `fork_sized`: task `k` of `plan` gets a
    /// child token of `plan.child(k).1` slots. More `jobs` than tasks pull job
    /// indices from a shared counter; otherwise job `k` runs on task `k`,
    /// exactly once (`fork_sized_slots` relies on this for disjoint slots).
    fn fork_plan<F>(self, plan: &Plan<'_>, jobs: usize, f: F)
    where
        F: Fn(usize, Exec<'_>) + Sync,
    {
        let tasks = plan.children();
        // Two or more tasks are this root's parallel use: they share the one
        // activation with every child made here.
        let team = match self.team {
            Some(t) if tasks > 1 => Some(self.activate(t)),
            t => t,
        };
        let _released = self.track.release();
        let next = AtomicUsize::new(0);
        let this = &self;
        // The parent's placement, looked up here, on the region's leader, so
        // a child resolves its own from it on whichever thread runs it.
        let parent = self.pool.map(|_| Arc::clone(self.resolved()));
        let body = |k: usize, team_ids: Option<&[usize]>| {
            let _live = this.track.task();
            let (start, share) = plan.child(k);
            let child = || {
                Exec {
                    pool: this.pool,
                    // Every share of a validated plan is at least one.
                    budget: NonZeroUsize::new(share).unwrap_or(NonZeroUsize::MIN),
                    child: true,
                    track: this.track.child(),
                    team: team.zip(team_ids).map(|(t, ids)| TeamAuth {
                        ids,
                        // Share 0 runs on the calling thread, the team's leader; the
                        // others are led by members, which must not move onto the
                        // team leader's CPU because their share was not given it.
                        placement: if k > 0 { None } else { t.placement },
                        // Child `k > 0` is led by the member `split_raw` hands it,
                        // slot `ids[start - 1]`; its node is read only with a
                        // multi-node term (unknown otherwise, and never priced).
                        lead_node: match start.checked_sub(1) {
                            Some(lead) if k > 0 && t.awake.multi_node() => t
                                .ids
                                .get(lead)
                                .map_or(crate::pin::NO_NODE, |&id| t.awake.node(id)),
                            _ => t.lead_node,
                        },
                        ws: t.ws.map(|w| crate::workspace::WsCtx {
                            lead_uid: match start.checked_sub(1) {
                                Some(lead) if k > 0 => {
                                    t.ids.get(lead).map_or(w.lead_uid, |&id| id + 1)
                                }
                                _ => w.lead_uid,
                            },
                            ..w
                        }),
                        ..t
                    }),
                    _leader: None,
                    proc_bind: None,
                    map: OnceLock::new(),
                    origin: parent.as_ref().map(|parent| Origin {
                        parent,
                        start,
                        share,
                    }),
                }
            };
            if jobs <= tasks {
                f(k, child());
            } else {
                loop {
                    let job = next.fetch_add(1, Ordering::Relaxed);
                    if job >= jobs {
                        break;
                    }
                    f(job, child());
                }
            }
        };
        match (team, self.pool) {
            (Some(t), _) if tasks > 1 => {
                // The leader is on the CPU no member takes, where the team pinned
                // it; this call checks that (see `pin::home_pin`). Share 0 runs on
                // the calling thread, the leader; the others are led by members.
                let _home = self.leader_home(t);
                split_raw(Some(t.awake), t.ids, plan, t.over, |k, ids| {
                    body(k, Some(ids));
                });
            }
            (None, Some(pool)) if tasks > 1 => {
                sched::run_tasks(pool, tasks, &self.track, |k| body(k, None));
            }
            _ => {
                let _pin = self.inline_pin();
                for k in 0..tasks {
                    // The members of child `k`, as `split_raw` hands them out.
                    // This arm runs every share on the calling thread, which
                    // leads the team.
                    let (start, size) = plan.child(k);
                    body(k, team.map(|t| &t.ids[start..start + size - 1]));
                }
            }
        }
    }

    /// Data-parallel loop over `0..len` in contiguous ranges.
    ///
    /// Uses at most `budget` tasks; every range is at least `grain` long except
    /// possibly the last, and together the ranges cover `0..len` exactly once.
    /// When one task suffices (`len <= grain`, a serial token) `f(0..len)` runs
    /// inline on the calling thread without any scheduler call. `len == 0` does
    /// nothing. On a plain token it needs a worker that no team holds, as
    /// [`fork`](Exec::fork) does (see "When no worker is left" there).
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::atomic::{AtomicUsize, Ordering};
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let covered = AtomicUsize::new(0);
    /// Exec::new(&pool, 2)?.for_ranges(10, 4.try_into().unwrap(), |r| {
    ///     covered.fetch_add(r.len(), Ordering::Relaxed);
    /// });
    /// assert_eq!(covered.into_inner(), 10);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn for_ranges<F>(self, len: usize, grain: NonZeroUsize, f: F)
    where
        F: Fn(Range<usize>) + Sync,
    {
        if len == 0 {
            return;
        }
        let (chunk, tasks) = split::range_plan(len, grain.get(), self.budget.get());
        let _released = self.track.release();
        let track = &self.track;
        let body = |k: usize| {
            let _live = track.task();
            f(split::chunk_range(len, chunk, k));
        };
        match (self.team, self.pool) {
            (Some(t), _) if tasks > 1 => {
                let t = self.activate(t);
                let _home = self.leader_home(t);
                spread_raw(Some(t.awake), t.ids, tasks, t.over, body);
            }
            (None, Some(pool)) if tasks > 1 => sched::run_tasks(pool, tasks, track, body),
            _ => {
                let _pin = self.inline_pin();
                for k in 0..tasks {
                    body(k);
                }
            }
        }
    }

    /// Co-scheduling for barrier-bearing kernels: runs `f(i)` for every
    /// `i in 0..budget` with all participants running concurrently, or refuses.
    ///
    /// A serial or budget-one token runs `f(0)` inline and returns `Ok`.
    /// Otherwise the pool is entered once and every participant runs on its own
    /// worker, so `f` may block on a barrier shared by the `budget`
    /// participants.
    ///
    /// # Errors
    ///
    /// Nothing runs and [`Refused`] is returned when co-scheduling cannot be
    /// guaranteed:
    ///
    /// * [`Refused::ForkChild`]: the token was produced by [`fork`](Exec::fork)
    ///   (or derived from such a token by `reborrow` or `limit`); its slots may
    ///   share workers with siblings. Roots from [`Exec::new`], and their
    ///   `reborrow`s and `limit`s, stay eligible.
    ///
    /// * [`Refused::CallerInPool`]: the calling thread is a worker of the
    ///   token's pool and would occupy a slot.
    /// * [`Refused::Unavailable`]: a worker of the pool is kept out because the system
    ///   refuses to give it back its own affinity mask; a plain token needs them all.
    ///   The call checks this once, before it queues the participants. A worker that is
    ///   refused its mask after that check, for example when a team that holds it ends,
    ///   runs its share on the one CPU it has, and the call returns `Ok`.
    ///
    /// Callers must handle `Refused` by falling back to a barrier-free path.
    ///
    /// # Guarantee and limits
    ///
    /// Concurrent broadcasts on one pool are queued on every worker in the same
    /// order, so two of them cannot each hold half the workers. The participants
    /// are the pool's workers `0..budget`; if unrelated tasks that never finish
    /// occupy those workers, the broadcast waits for them. Keep barrier kernels on a pool whose workers are not held
    /// by blocking work of another token. On a plain token it waits for every worker of the
    /// pool, also those a team holds, until that team ends: the leader of such a team must
    /// not make the call, with or without a refused mask
    /// (see [`fork`](Exec::fork) for the entries that need one worker).
    ///
    /// On a plain token with budget above one, `broadcast` keeps Rayon's
    /// stealing wait (unlike [`fork`](Exec::fork),
    /// [`for_ranges`](Exec::for_ranges), and [`external`](Exec::external),
    /// which park a foreign-pool caller without stealing): when called from a
    /// worker of another Rayon pool, that worker runs its own pool's jobs on
    /// its stack while it waits. The foreign-pool precondition in
    /// [`Exec`'s `# Placement`](Exec#placement) applies here too: work run by
    /// `broadcast` from a foreign-pool worker must not wait, directly or
    /// through another thread, for a job of the caller's own pool, and callers
    /// must not drive plain-token `broadcast`s from queued jobs of another
    /// Rayon pool (which would nest on the stack). A [`Team`](crate::Team)
    /// token's `broadcast` dispatches on its reserved members instead and does
    /// not enter Rayon.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Barrier;
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let exec = Exec::new(&pool, 2)?;
    /// let barrier = Barrier::new(exec.budget().get());
    /// exec.broadcast(|_i| {
    ///     barrier.wait(); // every participant is running, or this call refused
    /// }).expect("called from a plain thread on a root token");
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn broadcast<F>(self, f: F) -> Result<(), Refused>
    where
        F: Fn(usize) + Sync,
    {
        if let Some(refused) = self.ineligible() {
            return Err(refused);
        }
        if let Some(t) = self.team {
            // Reserved members are exclusively this token's: every participant
            // runs at once, also for a child produced by `fork`.
            let t = if self.budget.get() > 1 {
                self.activate(t)
            } else {
                t
            };
            let _released = self.track.release();
            let track = &self.track;
            let _home = if self.budget.get() > 1 {
                self.leader_home(t)
            } else {
                None
            };
            spread_raw(Some(t.awake), t.ids, self.budget.get(), t.over, |i| {
                let _live = track.task();
                f(i);
            });
            return Ok(());
        }
        let pool = match self.pool {
            Some(pool) if self.budget.get() > 1 => pool,
            _ => {
                let _pin = self.inline_pin();
                let _live = self.track.task();
                f(0);
                return Ok(());
            }
        };
        let _released = self.track.release();
        #[cfg(feature = "parallel")]
        return sched::broadcast(pool, &self.track, self.budget.get(), f);
        #[cfg(not(feature = "parallel"))]
        {
            let _ = pool;
            f(0);
            Ok(())
        }
    }

    /// Whether [`broadcast`](Exec::broadcast) would run right now, without
    /// consuming the token.
    ///
    /// True exactly when `broadcast` would not return [`Refused`]: the token is
    /// not derived from [`fork`](Exec::fork), the calling thread is not a
    /// worker of its pool, and no worker is kept out
    /// ([`Refused::Unavailable`]). A serial or budget-one token returns true, because
    /// `broadcast` then runs `f(0)` inline. The answer depends on the calling
    /// thread, so ask it on the thread that will broadcast. It is about this moment: a
    /// worker can be kept out, or come back, before the `broadcast` that follows, which
    /// may then be refused after a `true`. Handle its `Refused` all the same.
    ///
    /// Use it before building an expensive setup that only a broadcast needs,
    /// instead of paying for the setup and then being refused.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let exec = Exec::new(&pool, 2)?;
    /// assert!(exec.can_broadcast());
    /// exec.fork(1, |_, child| {
    ///     let predicted = child.can_broadcast();
    ///     assert_eq!(child.broadcast(|_| {}).is_ok(), predicted);
    /// });
    /// assert!(Exec::serial().can_broadcast());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn can_broadcast(&self) -> bool {
        self.ineligible().is_none() && self.all_workers_serve()
    }

    /// Whether a broadcast of this token finds every worker it needs: `broadcast` asks the
    /// same once it is announced (`sched::broadcast`).
    fn all_workers_serve(&self) -> bool {
        match self.pool {
            Some(pool) if self.team.is_none() && self.budget.get() > 1 => {
                pool.awake.all_have_their_masks()
            }
            _ => true,
        }
    }

    /// The refusal rule of the token and the calling thread, shared by `broadcast` and
    /// `can_broadcast`.
    fn ineligible(&self) -> Option<Refused> {
        if self.team.is_some() {
            return None;
        }
        let pool = match self.pool {
            Some(pool) if self.budget.get() > 1 => pool,
            _ => return None,
        };
        if self.child {
            return Some(Refused::ForkChild);
        }
        if sched::in_pool(pool) {
            return Some(Refused::CallerInPool);
        }
        None
    }

    /// Hands the budget as a plain width to a library outside this stack.
    ///
    /// This is the only place a bare width exists. The token is consumed, the
    /// pool is entered once (inline when the token is serial, has a budget of
    /// one, or the caller already is a worker of the pool) and `f` receives the
    /// budget, for example to build `faer::Par::rayon(width)` or to set a vendor
    /// BLAS thread count. Whatever the library schedules with that width runs on
    /// this pool, never on an ambient one. How the library divides the width is
    /// its own responsibility. Without the `parallel` feature, `f` runs inline
    /// and receives a width of one.
    ///
    /// # Width
    ///
    /// When the pool is entered (a budget above one on a pooled token), `f` runs
    /// inside the pool's private scheduler, and that scheduler keeps the pool's
    /// width. Plain Rayon code inside `f` then runs on [`Pool::width`] workers
    /// whatever the budget is — `par_iter`, `rayon::join`, `rayon::scope`,
    /// `rayon::broadcast` — and `rayon::current_num_threads()` reports the pool's
    /// width (`tests/parallel.rs::external_does_not_narrow_rayon_to_the_budget`).
    ///
    /// Budget conservation inside `f` is the called library's responsibility:
    /// pass the width to the library's own knob (`faer::Par::rayon(width)`,
    /// `OMP_NUM_THREADS`, a vendor `set_num_threads`) and let the library divide
    /// it. threadteam does not narrow the scheduler inside `f`, and it does not
    /// count what a library schedules there. Giving `f` a Rayon view of its own
    /// width needs a runtime per CPU set (own team threads plus a separate Rayon
    /// pool, handed over at a park): the own-threads line, threadteam-rs#79 and
    /// #20, not this branch.
    ///
    /// # Placement
    ///
    /// The token's reserved members are **lent** for the call: each restores its
    /// own affinity mask and serves the pool's jobs until the call returns. The
    /// calling thread does the same when it is itself a pinned participant of
    /// this pool (for example a member that leads a [`fork`](Exec::fork) child),
    /// so the foreign work does not keep a team's single-CPU placement, with one
    /// exception: when the system refuses a thread its own mask, the thread serves the
    /// foreign work on the one CPU it has. It is not withheld, because a
    /// `rayon::broadcast` inside `f` needs every worker and would never return without
    /// it. For the same reason a worker outside the team that is refused its own mask
    /// runs its share of such a broadcast there, and whatever else is in its own Rayon
    /// queue. The lent members and the calling thread are back on their CPUs before they do
    /// team work again, also when `f` unwinds (two `sched_setaffinity` per lent member and
    /// call, on that member), and whatever `f` did to their affinity. A member that the system does not let back runs no
    /// team work: this call panics when that member is the calling thread, else the
    /// next section does, until a retry succeeds.
    ///
    /// While `f` runs, its thread joins no team when it waits in a `rayon::join`. Another
    /// worker that runs a part of `f`'s Rayon work can, in a join of its own: that part
    /// then ends only after the reservation, and after the worker has its own mask back.
    ///
    /// With a budget of one, `f` runs on the calling thread as it is. The leader of a
    /// [`Team`](crate::Team) is on one CPU: a library that starts threads of its own
    /// there needs [`TeamExec::external`](crate::TeamExec::external).
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::Exec;
    ///
    /// let width = Exec::serial().external(|width| width.get());
    /// assert_eq!(width, 1);
    /// ```
    pub fn external<R: Send>(self, f: impl FnOnce(NonZeroUsize) -> R + Send) -> R {
        #[cfg(feature = "parallel")]
        if let Some(pool) = self.pool {
            if self.budget.get() > 1 {
                let width = self.budget;
                let _released = self.track.release();
                // `f` may call `rayon::broadcast`, which needs every worker, also one
                // that is owed its mask.
                let _under_way = pool.awake.broadcasting();
                // A team token lends its reserved members to the pool for the
                // call: the library's Rayon work runs on them as well.
                // Lending members is this root's parallel use.
                let _lent = self.team.map(|t| {
                    let t = self.activate(t);
                    LendGuard::new(t.awake, t.ids)
                });
                // The calling thread may itself be a pinned participant of this
                // pool (the member that leads a `fork` child, or a token used
                // from inside a share): it restores its own mask before it
                // serves foreign work, as a lent member does.
                let unpinned = sched::unpin_worker(pool);
                let out = sched::enter(pool, &self.track, move || f(width));
                unpinned.repin();
                return out;
            }
        }
        let _pin = self.inline_pin();
        f(NonZeroUsize::MIN)
    }

    /// Reserves `budget - 1` pool members for the scope of `f` and hands `f`
    /// the exclusive [`TeamExec`] authority over them and the calling thread.
    ///
    /// The calling thread is participant 0 (the leader); the members are
    /// pool workers that stay reserved, spinning and serving no Rayon job,
    /// until `f` returns (or unwinds). A serial or budget-one token yields a
    /// team of one without touching the pool.
    ///
    /// Acquisition never waits for a Rayon job that is already running. Idle
    /// members of an earlier team (see [`WaitPolicy`]) are claimed with a
    /// compare-and-swap; missing ones are requested from the pool, and the
    /// call waits at most the pool's acquisition timeout
    /// ([`PoolBuilder::acquire_timeout`](crate::PoolBuilder::acquire_timeout))
    /// for idle workers to wake. If not all members are there by then, every
    /// tentative claim is released and nothing runs. Before `f` is called,
    /// every participant has acknowledged on its own thread.
    ///
    /// The token stays with the caller (this takes `&mut self`), so a refused
    /// acquisition leaves it available for a barrier-free fallback such as
    /// [`fork`](Exec::fork). It is conserved as usual: while `f` runs the token
    /// is borrowed.
    ///
    /// On a plain token this call opens a **root team scope**: it reads the calling
    /// thread's affinity mask. With
    /// [`PoolBuilder::proc_bind`](crate::PoolBuilder::proc_bind) pinning
    /// (anything but [`ProcBind::Unpinned`](crate::ProcBind::Unpinned); the
    /// default) it places every member on its own CPU of that mask and pins the
    /// leader to the first one, for the scope. A mask with fewer CPUs than
    /// participants places nobody
    /// ([`Pool::pin_skips`](crate::Pool::pin_skips) counts it).
    ///
    /// On a token of a [`Team`](crate::Team) the call places nobody: the
    /// participants stay where the `Team` put them when it was made, whatever the
    /// token's budget. A vendor call from the leader goes through
    /// [`TeamExec::external`], which widens its mask for that call. If one of the
    /// token's members sleeps, the call wakes them all and does not wait for them
    /// (no section, no join, no lock that a member can hold; on a Unix without
    /// futexes `std`'s own wake uses a mutex),
    /// so that they are awake when the first sections come. A member that the
    /// scope never uses then spins for one wait and sleeps again. An
    /// oversubscribed scope wakes nobody. On a thread other than the one that made
    /// the `Team`, the call can pin the calling thread for the scope, inside the mask
    /// it has.
    ///
    /// Whether or not pinning is on, a root scope records whether it is
    /// *oversubscribed* (more participants than CPUs in the mask), which decides
    /// how the members park and how a joining leader waits. Scopes of reborrowed,
    /// narrower and child tokens inherit that answer. See the design record.
    ///
    /// # Errors
    ///
    /// [`Refused::Unavailable`] when the members could not be reserved.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool, Refused};
    ///
    /// let pool = Pool::builder().threads(4).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let mut exec = Exec::new(&pool, 4)?;
    /// match exec.team(|team| team.size().get()) {
    ///     Ok(n) => assert!(n >= 1),
    ///     Err(Refused::Unavailable) => exec.fork(4, |_, _| {}), // barrier-free fallback
    ///     Err(_) => unreachable!(),
    /// }
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn team<R>(
        &mut self,
        f: impl for<'team> FnOnce(TeamExec<'team>) -> R,
    ) -> Result<R, Refused> {
        self.team_with(WaitOverride::new(), f)
    }

    /// [`team`](Exec::team) with a scoped override of the waiting policy.
    ///
    /// The override applies to this operation only and is inherited by the
    /// children of the team; the pool's defaults are not changed. It governs
    /// the idle interval after this reservation ends and never weakens the
    /// reservation itself.
    ///
    /// # Errors
    ///
    /// [`Refused::Unavailable`] when the members could not be reserved.
    pub fn team_with<R>(
        &mut self,
        over: WaitOverride,
        f: impl for<'team> FnOnce(TeamExec<'team>) -> R,
    ) -> Result<R, Refused> {
        self.team_scope(over, None, f)
    }

    /// [`team_with`](Exec::team_with), where the root scope of a plain token
    /// records its placement in `placement`, as [`Pool::into_team`] records a
    /// [`Team`](crate::Team)'s (`0` when it placed nobody), so that a team token over the reservation dispatches as
    /// a placed one. A token that carries a team keeps its own placement and
    /// ignores `placement`.
    pub(crate) fn team_scope<R>(
        &mut self,
        over: WaitOverride,
        placement: Option<&crate::pin::TeamHome>,
        f: impl for<'team> FnOnce(TeamExec<'team>) -> R,
    ) -> Result<R, Refused> {
        if let Some(t) = self.team {
            // A scope of two or more participants hands the team over: that is
            // this root's parallel use. A scope of one stays inline.
            let t = if t.ids.is_empty() {
                t
            } else {
                self.activate(t)
            };
            // Carried members: the (sub)team is available without acquisition.
            let mut team = TeamExec {
                awake: Some(t.awake),
                ids: t.ids,
                policy: t.policy.with(over),
                track: self.track.alias(),
                over: t.over,
                // Only with a multi-node term: the home's node is a topology
                // lookup, which a pool without one may not have loaded.
                lead_node: if t.awake.multi_node() {
                    t.lead()
                } else {
                    crate::pin::NO_NODE
                },
                owner: t.owner,
                map: TeamMap::Owned(OnceLock::new()),
                origin: None,
                ws: t.ws,
            };
            // Only the root token minted by a `Team` opens a root scope: the root
            // pressure and the members' spin budget are decided by the CPU set of
            // the thread that enters it, and descendants inherit them. An
            // exclusive root that is still not set up (a scope of one
            // participant) does none of this: it has no members to pace.
            if self._leader.is_some() && t.lazy.is_none() {
                let oversubscribed = crate::pin::oversubscribed(team.size().get());
                team.over = oversubscribed;
                if let Some(awake) = team.awake {
                    awake.set_spin_budget(team.ids, awake.spin_budget(oversubscribed));
                }
                if let Some(auth) = self.team.as_mut() {
                    auth.over = oversubscribed;
                    if let Some(owner) = auth.lazy {
                        owner.set_exclusive_over(oversubscribed);
                    }
                }
            }
            // Members that went to sleep since the last call wake while this thread
            // opens the scope and works towards its first sections. Not in an
            // oversubscribed scope: its members sleep again after a few polls, and
            // until then they take CPU from the participants. After the spin budget
            // above, which the woken members read.
            if let Some(awake) = team.awake.filter(|_| !team.over) {
                awake.pre_wake(team.ids);
            }
            // No scope of a team token places anybody: the participants are where
            // the `Team` put them when it was made, and the scope reports that
            // placement (threadteam-rs#154).
            let _ = team.map.lock().set(Arc::clone(self.resolved()));
            let home = if team.size().get() > 1 {
                self.leader_home(t)
            } else {
                None
            };
            // On a thread the `Team` did not bind, the scope stands on its own pin.
            if let Some(pin) = &home {
                team.owner = pin.owner();
            }
            return Ok(f(team));
        }
        let pool = match self.pool {
            Some(pool) if self.budget.get() > 1 => pool,
            _ => {
                let policy = self.pool.map_or(WaitPolicy::DEFAULT, Pool::wait_policy);
                // The map is read before the pin, from the caller's own mask.
                let map = Arc::clone(self.resolved());
                let pin = self.inline_pin();
                return Ok(f(TeamExec {
                    owner: pin
                        .as_ref()
                        .map_or(crate::pin::NO_OWNER, crate::pin::LeaderPin::owner),
                    awake: None,
                    ids: &[],
                    policy: policy.with(over),
                    track: self.track.alias(),
                    over: false,
                    lead_node: crate::pin::NO_NODE,
                    map: TeamMap::Owned(OnceLock::from(map)),
                    origin: None,
                    ws: None,
                }));
            }
        };
        let policy = pool.wait_policy().with(over);
        // Root-scope entry: the CPU set of this calling thread decides both the
        // placement of the participants and whether the scope is
        // oversubscribed, whatever the pool's pinning setting.
        let oversubscribed = crate::pin::oversubscribed(self.budget.get());
        let reservation = pool.awake.acquire(
            pool,
            self.budget.get() - 1,
            policy,
            pool.awake.spin_budget(oversubscribed),
        )?;
        let mut team = TeamExec {
            awake: Some(&pool.awake),
            ids: &reservation.ids,
            policy,
            track: self.track.alias(),
            over: oversubscribed,
            // Set by `pin_scope` when it places the team.
            lead_node: crate::pin::NO_NODE,
            owner: crate::pin::NO_OWNER,
            map: TeamMap::Owned(OnceLock::new()),
            origin: None,
            ws: None,
        };
        // The pin (or unpin) section is also the acknowledgement; without
        // pinning the participants acknowledge as before. The guard gives the
        // leader its mask back when the scope ends or unwinds.
        let pin = if team.size().get() > 1 {
            pin_scope(&mut team, placement, self.proc_bind)
        } else {
            None
        };
        match &pin {
            Some(ScopePin(Some(leader))) => team.owner = leader.owner(),
            Some(ScopePin(None)) => {}
            None => team.acknowledge(),
        }
        // A scope that ran no pin section (pinning off, no mask) places nobody.
        let _ = team
            .map
            .lock()
            .set(pool.awake.placer.unknown(team.size().get()));
        let _pin = pin;
        // A member still has the mask of its previous reservation, and the system
        // refused to take it back: nothing runs. The release keeps the member out of
        // reach until it has its own mask.
        if pool.awake.any_refused(&reservation.ids) {
            return Err(Refused::Unavailable);
        }
        Ok(f(team))
    }

    /// Root id of this token in the [`ledger`](crate::ledger), if it has one.
    ///
    /// Tokens from [`Exec::new`] are roots; children and reborrows report the
    /// root of their origin; [`Exec::serial`] has none.
    ///
    /// Available with the `ledger` cargo feature.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(1).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// assert!(Exec::new(&pool, 1)?.ledger_root().is_some());
    /// assert!(Exec::serial().ledger_root().is_none());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[cfg(feature = "ledger")]
    pub fn ledger_root(&self) -> Option<u64> {
        self.track.root_id()
    }
}

/// The base of the slots of a [`Exec::fork_sized_slots`] call, shared by
/// its children; each child derives only its own element.
struct SlotBase<S>(*mut S);

// SAFETY: children on other threads each obtain a `&mut S` to a distinct
// element through the shared base (see `fork_sized_slots`), which is sending
// that `S` to the child's thread; `S: Send` makes that sound.
unsafe impl<S: Send> Sync for SlotBase<S> {}

impl<S> SlotBase<S> {
    /// Element `i`; a method so that closures capture the whole `Sync` base,
    /// not its raw-pointer field.
    fn at(&self, i: usize) -> *mut S {
        self.0.wrapping_add(i)
    }
}

/// What a root team scope holds while it is open: the leader's pin to `S[0]`,
/// if it was placed. Dropping it (scope end or unwind) gives `S` back.
struct ScopePin(Option<crate::pin::LeaderPin>);

/// What [`place`] did.
pub(crate) enum Placing<L> {
    /// Nothing ran: participant pinning is off for this pool, the platform has no
    /// CPU set (off Linux), or the calling thread's mask could not be read. The
    /// caller acknowledges the members itself.
    Off,
    /// The participants cannot each have a CPU, or the clause is `Unpinned`: the
    /// members run on the masks they own. The unpin section ran.
    Unplaced,
    /// The pin section ran: what the leader's pin returned, and whether every
    /// member is on its CPU.
    Placed { leader: L, members: bool },
}

/// Places a root scope of a plain token ([`place`]). The leader is pinned to
/// `S[0]` for the life of the scope (`pin::LeaderPin`, one `sched_setaffinity`
/// now and one when the returned guard drops). Best effort: a refused pin leaves
/// a participant where it was.
///
/// `None` when nothing ran; `Some` when a section ran (pin or unpin), which also
/// served as the acknowledgement; keep the guard alive for the scope.
fn pin_scope(
    team: &mut TeamExec<'_>,
    placement: Option<&crate::pin::TeamHome>,
    clause: Option<ProcBind>,
) -> Option<ScopePin> {
    match place(team, placement, clause, crate::pin::LeaderPin::enter) {
        Placing::Off => None,
        Placing::Unplaced => Some(ScopePin(None)),
        Placing::Placed { leader, .. } => Some(ScopePin(leader)),
    }
}

/// Places the participants of `team` on the calling thread's CPU set `S`:
/// `pin_leader(S, S[0])` pins the leader, member `k` pins itself onto `P[k]`: the
/// `j`-th participant `places::assign` puts on a place over `S` takes the place's
/// `j`-th CPU (`domain_map::Placer`, which the scope's map is read from too),
/// under the region's `proc_bind` clause, else the pool's first entry, and the
/// pool's first `places` entry.
///
/// Called once for a [`Team`](crate::Team), when it is made, and once per root
/// scope of a plain token.
///
/// When `S`, or a place, has fewer CPUs than its participants nothing is pinned
/// and the skip is counted (`Pool::pin_skips`). Wrapping members around `S` puts
/// two of them on one CPU, which measured worse than the scheduler's placement
/// and worse than one thread (evo2, LU f64 512 with 8 participants wrapped onto
/// one CPU: 3.1 ms against 0.89 ms unpinned and 1.7 ms on one thread), so a team
/// that cannot be placed is not placed.
///
/// The placement is recorded in `placement` (the `Team`'s `pin::TeamHome`), which
/// its tokens report and check their leader against.
pub(crate) fn place<L>(
    team: &mut TeamExec<'_>,
    placement: Option<&crate::pin::TeamHome>,
    clause: Option<ProcBind>,
    pin_leader: impl FnOnce(&crate::pin::CpuMask, usize) -> L,
) -> Placing<L> {
    // The region's own `proc_bind` clause, else the pool's first entry. A
    // clause that pins pins even on a pool whose first entry is `Unpinned`.
    let Some(awake) = team
        .awake
        .filter(|awake| awake.pin || clause.is_some_and(|c| c != ProcBind::Unpinned))
    else {
        return Placing::Off;
    };
    let bind = clause.unwrap_or_else(|| awake.placer.bind(0));
    // The leader reads its own mask: that set is where the team is placed.
    let Some(set) = crate::pin::read_here() else {
        // Nothing is placed; the members are wherever an earlier reservation
        // left them, which is not this team's placement.
        if awake.multi_node() {
            awake.record_nodes(team.ids, None);
        }
        return Placing::Off;
    };
    // This thread just read its own mask, which is the count a later mint on it
    // would need: hand the read to the memo, so a mask another library changed is
    // seen by every mint after this scope without a second kernel call
    // (threadteam-rs#62).
    crate::pin::note_count(crate::pin::count(&set));
    // The nodes the members are pinned onto, for the multi-node term of the
    // team row (`WidthCosts::with_multi_node`); recorded only when one is
    // installed, so the default path does nothing more.
    let nodes = awake.multi_node();
    let resolved = awake
        .placer
        .root(Some(&crate::pin::mask_key(&set)), bind, team.size().get());
    let _ = team.map.lock().set(Arc::clone(&resolved));
    let order = match resolved.pin() {
        Pin::Cpus(cpus) => crate::pin::Placement(cpus),
        unplaced => {
            // `Unpinned` for this region, places that do not resolve over `S`,
            // or a participant that would share a CPU (a set, or a place,
            // with fewer CPUs than its participants: counted). The members run
            // on the masks they own.
            if nodes {
                awake.record_nodes(team.ids, None);
                team.lead_node = crate::pin::NO_NODE;
            }
            if *unplaced == Pin::TooFew {
                awake.pin_skips.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(placement) = placement {
                placement.set(None);
            }
            team.unpin_section();
            return Placing::Unplaced;
        }
    };
    // Participant 0's CPU, which no member takes. The leader goes there before
    // the pin section, so the scope opens with the leader home too.
    let Some(home) = order.get(0) else {
        return Placing::Off;
    };
    let leader = pin_leader(&set, home);
    if let Some(placement) = placement {
        placement.set(Some(&resolved));
    }
    if nodes {
        awake.record_nodes(team.ids, Some(order));
        team.lead_node = crate::pin::node_of(home);
    }
    let members = team.pin_section(&order);
    Placing::Placed { leader, members }
}

/// The placement a team token dispatches under: the [`Team`](crate::Team)'s
/// `pin::Home`, or `0` on a child that a member leads.
fn placement_home(auth: TeamAuth<'_>) -> crate::pin::Home {
    auth.placement.map_or(0, crate::pin::TeamHome::home)
}

impl fmt::Debug for Exec<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Exec")
            .field("budget", &self.budget)
            .field("pooled", &self.pool.is_some())
            .field("child", &self.child)
            .field("team", &self.team.is_some())
            .finish()
    }
}
