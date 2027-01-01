//! [`Team`]: members reserved for the lifetime of an owner.

use crate::awake::Reservation;
use crate::error::Refused;
use crate::exec::{Exec, TeamAuth};
use crate::policy::{WaitOverride, WaitPolicy};
use crate::pool::Pool;
use crate::workspace::{default_limit, WorkspaceStats, WorkspaceStore};
use core::fmt;
use core::num::NonZeroUsize;
use core::sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::thread::ThreadId;

/// Who currently leads the team: at most one thread at a time.
pub(crate) struct Gate {
    owner: Mutex<Option<ThreadId>>,
    free: Condvar,
}

/// Held by the root token of a [`Team`].
///
/// A token from [`Team::exec`] / [`Team::try_exec`] holds the leader gate:
/// dropping it frees the leadership. A token from [`Team::exec_mut`] holds no gate
/// (the `&mut Team` borrow is its exclusion), and dropping it does nothing.
/// Neither touches an affinity mask: the pins are the `Team`'s.
pub(crate) enum LeaderGuard<'t> {
    Shared(&'t Gate),
    Exclusive,
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        match *self {
            LeaderGuard::Shared(gate) => {
                crate::probe::hit(crate::probe::Probe::GateLock);
                *gate.owner.lock().unwrap_or_else(PoisonError::into_inner) = None;
                crate::probe::hit(crate::probe::Probe::Notify);
                gate.free.notify_one();
            }
            LeaderGuard::Exclusive => {}
        }
    }
}

/// The setup of an exclusive root ([`Team::exec_mut`]), done once, by its first
/// multi-participant entry: the root pressure.
pub(crate) struct Activation {
    /// Whether the root scope is oversubscribed; a whole-team scope of the root
    /// token refreshes it, as it refreshes a shared token's.
    pub(crate) over: AtomicBool,
}

/// Pool members reserved for as long as this value lives.
///
/// An owner that has its pool to itself (an engine) moves the pool into a
/// `Team` with [`Pool::into_team`], which reserves `width - 1` workers once,
/// and mints tokens with
/// [`exec`](Team::exec). A minted token is an ordinary [`Exec`] that carries
/// the team's authority:
///
/// * `fork` and `for_ranges` dispatch as team sections: no Rayon entry, no
///   wake-up, no allocation. Children of `fork` carry the sub-team of their
///   share, so nested forks stay on reserved members.
/// * The thread that creates the team leads it, and **every participant, the
///   leader included, is pinned once, when the team is made**: with
///   [`PoolBuilder::proc_bind`](crate::PoolBuilder::proc_bind) on (Linux), and when
///   the creating thread's CPU set `S` has a CPU for every participant, the leader
///   is on `S[0]` and each member on a CPU of its own, until the team is released.
///   No token, section or scope moves anybody, so an operation that mints a fresh
///   token makes no affinity call. See *Placement* below for what that costs.
/// * `broadcast` runs on the reserved members (a `fork` child may broadcast
///   too: its members are its own); `can_broadcast` is always true.
/// * `team` returns the carried (sub)team at once, without acquisition.
/// * `external` hands the width as on any token and **lends the token's
///   members to the pool for the call**: they run the pool's Rayon jobs (the
///   library's work) instead of idling, and resume team service when the call
///   returns. A lent job that is still running delays the next section until it
///   finishes. A lent member has its own mask meanwhile and is back on its CPU
///   before it does team work again, whatever the job did to its affinity; if the
///   system refuses that, the member's share panics instead of running elsewhere.
///
/// # Placement
///
/// The team owns the placement; a token carries only the budget. To change the
/// granularity, split the budget for an operation
/// ([`Exec::fork_sized`](crate::Exec::fork_sized),
/// [`fork_sized_slots`](crate::Exec::fork_sized_slots)): a group is a run of
/// consecutive participants on the CPUs they already have, group 0 is led by the
/// calling thread and the others by their first member, and the next operation may
/// split differently, at no affinity call.
///
/// **While the team lives, the creating thread's affinity mask is one CPU.** What
/// that thread starts inherits it: a `std::thread`, a thread pool a vendor library
/// creates on first use, and **a child process** (`std::process::Command`; it sees
/// one CPU). Start such things before the team, or inside
/// [`TeamExec::external`](crate::TeamExec::external), which gives the thread its
/// whole set for one call. A [`Pool`] built there is not affected. Releasing the
/// team (drop, [`into_pool`](Team::into_pool), or unwinding) gives the thread the
/// set it had before the team was made.
///
/// Therefore
///
/// * a `Team` is neither `Send` nor `Sync`: it is made, used and released on one
///   thread. To lead a team on another thread, move the [`Pool`] there and call
///   [`Pool::into_team`] on it. A token may cross threads; on a foreign thread it
///   pins that thread for each section and gives its mask back;
/// * a thread leads one team with workers at a time: a second `into_team` on it
///   returns [`Refused::AlreadyLeads`], whether either team is pinned or not, because
///   the new workers would get the one CPU of this thread;
/// * teams of several threads are not coordinated: give each thread a CPU set of
///   its own before it makes its team, or they share CPUs.
///
/// A team that is not placed (`ProcBind::Unpinned`, a set with fewer CPUs than
/// participants, a platform without affinity) leaves every mask as it is; the points
/// above hold for it too.
///
/// **A team of width 1 is allowed next to another one.** It has no worker and pins
/// nobody, also under [`PoolBuilder::cpus`](crate::PoolBuilder::cpus): its leader
/// stays where it is, and making or releasing it changes nothing for the other team.
///
/// ```
/// use threadteam::Pool;
///
/// let pool = || Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build();
/// let team = pool()?.into_team(2).expect("the first team of this thread");
/// let serial = pool()?.into_team(1).expect("a team of one is allowed");
/// assert_eq!(serial.size().get(), 1);
/// if team.size().get() > 1 {
///     // A second team with workers is not.
///     assert!(pool()?.into_team(2).is_err());
/// }
/// # Ok::<(), threadteam::Error>(())
/// ```
///
/// ```compile_fail,E0277
/// fn needs_send<T: Send>() {}
/// needs_send::<threadteam::Team>(); // move the `Pool` instead
/// ```
///
/// ```
/// fn needs_send<T: Send>() {}
/// needs_send::<threadteam::Pool>();
/// ```
///
/// Reserved members wait for work in staged episodes: they spin for the pool's
/// spin budget ([`PoolBuilder::spin_polls`](crate::PoolBuilder::spin_polls)),
/// yield a few times, then **park** while staying reserved; they do not return
/// to Rayon until the `Team` is dropped (`docs/design/waiting.md`). The next
/// dispatch wakes a parked member through its slot's parker, which costs a
/// syscall on the first dispatch after a park (`benches/wake_probe.rs`) and one
/// atomic read-modify-write for a warm one.
///
/// # Serialization of callers
///
/// The calling thread is the leader of every section, so a team has one
/// leader at a time. [`exec`](Team::exec) **blocks** until the previous token
/// (and everything derived from it by `reborrow`) was dropped;
/// [`try_exec`](Team::try_exec) returns [`Refused::Busy`] instead. Minting a
/// second token on the thread that still holds one would wait for itself, so
/// `exec` panics in that case.
///
/// A `Team` **owns** its [`Pool`] and has no lifetime: an engine stores a `Team`
/// (or a plain `Pool` when it wants no team). `Pool` is not `Clone`, no method
/// hands out a second handle, and [`pool`](Team::pool) only borrows. Dropping
/// the `Team` releases the members and then drops the pool, which ends its team
/// members: a pool with the default thread settings hands its idle workers to a
/// process-wide cache keyed by width, which the next default pool of that width
/// takes instead of starting threads, while a pool with
/// [`thread_name`](crate::PoolBuilder::thread_name), an `on_start` hook, a
/// `stack_size` or a `qos` of its own has dedicated workers and does join them;
/// [`into_pool`](Team::into_pool) releases the members and gives the pool back
/// instead. Tokens borrow the `Team`, so none outlives it.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
/// use std::sync::atomic::{AtomicUsize, Ordering};
/// use threadteam::Pool;
///
/// let pool = Pool::builder().threads(4).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
/// let team = pool.into_team(4).expect("an idle pool");
/// let sum = AtomicUsize::new(0);
/// let exec = team.exec(4); // blocks while another thread leads
/// exec.for_ranges(100, NonZeroUsize::MIN, |r| {
///     sum.fetch_add(r.len(), Ordering::Relaxed);
/// });
/// assert_eq!(sum.into_inner(), 100);
/// # Ok::<(), threadteam::Error>(())
/// ```
pub struct Team {
    // Field order matters: the calling thread has its mask back before the members
    // are released, and the members are released before the pool is dropped.
    /// The creating thread's side: the mark that it leads a team and its pin on
    /// `S[0]`. Makes the `Team` neither `Send` nor `Sync`.
    leads: crate::pin::Leads,
    pub(crate) core: TeamCore,
}

/// The part of a [`Team`] its tokens refer to. It is `Sync`, so tokens and their
/// children may cross threads while the `Team` itself stays on its own.
pub(crate) struct TeamCore {
    /// The CPU the leader is pinned to (`pin::Home`), or `0` when the team is not
    /// placed, and the placement (the map the team's tokens and scopes report).
    /// Written once, when the team is made.
    placement: crate::pin::TeamHome,
    /// The owner the leader's pin is recorded under (`pin::Leads::owner`).
    owner: crate::pin::Owner,
    reservation: Reservation,
    policy: WaitPolicy,
    gate: Gate,
    /// The workspace entries: per-member slots and per-domain panels that
    /// follow placement ([`TeamExec::reserve`](crate::TeamExec::reserve)).
    pub(crate) workspace: WorkspaceStore,
    /// The budget of the live [`exec_mut`](Team::exec_mut) token (written
    /// under `&mut self`, before the token exists).
    exclusive_budget: usize,
    /// That token's root setup, made by its first multi-participant entry
    /// (`Exec::activate`); empty while it runs only inline work.
    pub(crate) active: OnceLock<Activation>,
    pool: Pool,
}

/// [`Pool::into_team`] could not make the team: the pool is handed back.
///
/// # Examples
///
/// ```
/// let pool = threadteam::Pool::builder().threads(2).build()?;
/// match pool.into_team(2) {
///     Ok(team) => drop(team),
///     Err(e) => {
///         let _reason = e.reason();
///         let pool = e.into_pool(); // fall back to plain tokens
///         assert!(pool.width().get() >= 1);
///     }
/// }
/// # Ok::<(), threadteam::Error>(())
/// ```
pub struct IntoTeamError {
    pool: Pool,
    reason: Refused,
}

impl IntoTeamError {
    /// Why the team could not be made.
    pub fn reason(&self) -> Refused {
        self.reason
    }

    /// The pool, unchanged.
    pub fn into_pool(self) -> Pool {
        self.pool
    }
}

impl fmt::Debug for IntoTeamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IntoTeamError")
            .field("reason", &self.reason)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for IntoTeamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cannot turn the pool into a team: {}", self.reason)
    }
}

impl std::error::Error for IntoTeamError {}

impl Pool {
    /// Moves the pool into a [`Team`] that reserves `width - 1` members for as
    /// long as it lives.
    ///
    /// `width` counts the leader and is clamped to the pool width; zero is
    /// treated as one. Acquisition never waits for a running Rayon job (see
    /// [`Exec::team`](crate::Exec::team)). Members park after the pool's spin
    /// budget without work ([`PoolBuilder::spin_polls`](crate::PoolBuilder::spin_polls)).
    ///
    /// The calling thread becomes the leader, and every participant is pinned here,
    /// once (see [`Team`]'s *Placement*): the caller's mask is one CPU until the
    /// team is released. A team of width 1 pins nobody.
    ///
    /// # Errors
    ///
    /// [`IntoTeamError`] gives the pool back with the [`Refused`] reason. Every thread
    /// that was pinned is given its own mask back first, as far as the system allows
    /// it (see [`Refused::PinFailed`]):
    ///
    /// * [`Refused::AlreadyLeads`]: this thread leads a live team with workers already,
    ///   and `width` is above 1 (pinned or not);
    /// * [`Refused::Unavailable`]: the members could not all be reserved; the caller
    ///   falls back to plain tokens;
    /// * [`Refused::PinFailed`]: the system refused to pin a participant, or to give
    ///   a worker back the mask it had before an earlier reservation.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder()
    ///     .threads(3)
    ///     .acquire_timeout(std::time::Duration::from_secs(10))
    ///     .build()?;
    /// let team = pool.into_team(3).expect("an idle pool");
    /// assert_eq!(team.size().get(), team.pool().width().get().min(3));
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn into_team(self, width: usize) -> Result<Team, IntoTeamError> {
        self.into_team_with(width, WaitOverride::new())
    }

    /// [`into_team`](Pool::into_team) with an override of the wait policy of
    /// the reservation. The reserved members' waits for work use the pool's spin
    /// budget, not `idle_spin` (`docs/design/waiting.md`); the override is kept
    /// for the policy the team reports.
    ///
    /// # Errors
    ///
    /// As [`into_team`](Pool::into_team).
    pub fn into_team_with(self, width: usize, over: WaitOverride) -> Result<Team, IntoTeamError> {
        let width = width.clamp(1, self.width().get());
        // A team of one has no worker that could inherit the leader's one CPU and
        // pins nobody, so it may stand next to another team. Any other team is
        // refused on a leading thread, pinned or not.
        let leads = if width == 1 {
            crate::pin::Leads::alone()
        } else {
            match crate::pin::Leads::claim() {
                Some(leads) => leads,
                None => {
                    return Err(IntoTeamError {
                        pool: self,
                        reason: Refused::AlreadyLeads,
                    })
                }
            }
        };
        let policy = self.wait_policy().with(over);
        // On drop the members leave at once.
        let release = WaitPolicy::new(Duration::ZERO, false);
        let reservation =
            match self
                .awake
                .acquire(&self, width - 1, release, self.awake.spin_budget(false))
            {
                Ok(r) => r,
                Err(reason) => return Err(IntoTeamError { pool: self, reason }),
            };
        let workspace =
            WorkspaceStore::new(self.width().get(), self.topology(), self.workspace_limit());
        let team = Team {
            core: TeamCore {
                placement: crate::pin::TeamHome::new(),
                owner: leads.owner(),
                reservation,
                policy,
                gate: Gate {
                    owner: Mutex::new(None),
                    free: Condvar::new(),
                },
                workspace,
                exclusive_budget: 1,
                active: OnceLock::new(),
                pool: self,
            },
            leads,
        };
        if width > 1 && !team.place() {
            return Err(IntoTeamError {
                pool: team.into_pool(),
                reason: Refused::PinFailed,
            });
        }
        // The default cap follows the pool's topology (D9): every domain of
        // it, not the domains of any one token's placement.
        let topology = team.core.pool.topology();
        let domains: Vec<crate::DomainKey> = (0..topology.domain_count())
            .map(crate::DomainKey::from_index)
            .collect();
        team.core.workspace.set_team_width(width);
        team.core
            .workspace
            .set_default_limit(default_limit(topology, &domains, width));
        Ok(team)
    }
}

impl Team {
    /// Pins every participant, the calling thread included, on its own CPU: the one
    /// placement of the team's life. Every participant acknowledges on its own
    /// thread. `false` when a pin failed: every member has tried to undo its pin by
    /// then (the release keeps one that was refused out of reach, `Awake::release`),
    /// and releasing the team undoes the leader's.
    fn place(&self) -> bool {
        let mut token = self.exec(self.size().get());
        token
            .team(|mut team| {
                use crate::exec::{place, Placing};
                let placed =
                    match place(&mut team, Some(&self.core.placement), None, |set, home| {
                        self.leads.bind(set, home)
                    }) {
                        Placing::Off => {
                            team.acknowledge();
                            true
                        }
                        Placing::Unplaced => true,
                        Placing::Placed {
                            leader: true,
                            members: true,
                        } => true,
                        Placing::Placed { .. } => {
                            // Every member asks for its own mask back, on its own
                            // thread, before this section returns. Only then may the
                            // release make the slots claimable, and only those of the
                            // members that got it (`Awake::release`).
                            team.unpin_section();
                            false
                        }
                    };
                // A member may still have the mask of an earlier reservation.
                placed && !self.core.pool.awake.any_refused(team.ids)
            })
            .unwrap_or(false)
    }

    /// The owned pool, borrowed (for `width`, `resident_members`, or plain
    /// tokens next to the team). It cannot be cloned or moved out of a `&Team`.
    pub fn pool(&self) -> &Pool {
        &self.core.pool
    }

    /// What the team's workspace retains: entries, bytes and the effective cap.
    ///
    /// The cap is `PoolBuilder::workspace_limit` or
    /// [`set_workspace_limit`](Self::set_workspace_limit) when given, else
    /// `max(100 MiB, 2 × Σ L3 of the team's domains + 2 × width × L2)`
    /// from the pool's [`Topology`](crate::Topology) (an unknown cache size
    /// counts as zero).
    pub fn workspace_stats(&self) -> WorkspaceStats {
        self.core.workspace.stats()
    }

    /// Sets the workspace cap. A cap below the retained bytes first frees the
    /// idle entries (all of them: `&mut self` means no reservation is live).
    pub fn set_workspace_limit(&mut self, bytes: usize) {
        self.core.workspace.set_limit(bytes);
    }

    /// Frees every workspace entry and keeps the configured cap.
    pub fn clear_workspace(&mut self) {
        self.core.workspace.clear();
    }

    /// Test support: the OS allocation after `n` more successful ones fails
    /// (`None`: no injection).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_workspace_alloc_after(&self, n: Option<usize>) {
        self.core.workspace.fail_after(n);
    }

    /// Releases the members, gives the calling thread the CPU set it had before the
    /// team was made, and gives the pool back.
    pub fn into_pool(self) -> Pool {
        let Team { leads, core } = self;
        drop(leads);
        let TeamCore {
            reservation, pool, ..
        } = core; // the workspace pages go with the rest
        drop(reservation);
        pool
    }

    /// The reserved member slots (tests).
    #[cfg(all(test, feature = "parallel", target_os = "linux"))]
    pub(crate) fn reservation_ids(&self) -> &[usize] {
        &self.core.reservation.ids
    }

    /// Number of participants: the leader plus the reserved members.
    pub fn size(&self) -> NonZeroUsize {
        self.core.size()
    }

    /// A token of `budget` slots (clamped to `1..=size`) carrying the team's
    /// authority. Blocks until no other token of this team lives.
    ///
    /// # Panics
    ///
    /// When the calling thread already holds a token of this team, because
    /// waiting would never end. Use [`try_exec`](Team::try_exec) or
    /// `reborrow` the token you hold.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let team = pool.into_team(2).expect("an idle pool");
    /// {
    ///     let exec = team.exec(2);
    ///     assert!(team.try_exec(2).is_err()); // this thread leads already
    ///     drop(exec);
    /// }
    /// assert!(team.try_exec(2).is_ok());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn exec(&self, budget: usize) -> Exec<'_> {
        crate::probe::hit(crate::probe::Probe::ThreadId);
        let me = std::thread::current().id();
        crate::probe::hit(crate::probe::Probe::GateLock);
        let mut owner = self
            .core
            .gate
            .owner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        loop {
            match *owner {
                None => break,
                Some(id) if id == me => {
                    panic!(
                        "Team::exec called by the thread that already holds a token of this team"
                    )
                }
                Some(_) => {
                    owner = self
                        .core
                        .gate
                        .free
                        .wait(owner)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
        *owner = Some(me);
        drop(owner);
        self.core.token(budget)
    }

    /// Like [`exec`](Team::exec) without waiting.
    ///
    /// # Errors
    ///
    /// [`Refused::Busy`] when a token of this team lives, on this thread or another.
    pub fn try_exec(&self, budget: usize) -> Result<Exec<'_>, Refused> {
        crate::probe::hit(crate::probe::Probe::GateLock);
        let mut owner = self
            .core
            .gate
            .owner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if owner.is_some() {
            return Err(Refused::Busy);
        }
        crate::probe::hit(crate::probe::Probe::ThreadId);
        *owner = Some(std::thread::current().id());
        drop(owner);
        Ok(self.core.token(budget))
    }

    /// A token of `budget` slots (clamped to `1..=size`, as
    /// [`exec`](Team::exec) clamps) for an owner that holds the team
    /// exclusively.
    ///
    /// The `&mut self` borrow serializes the callers at compile time, so this
    /// path takes no leader gate, never blocks, never reports
    /// [`Refused::Busy`] and never panics for re-entry: a second token of the
    /// same team cannot exist while this one lives. The token is the ordinary
    /// non-`Clone`, non-`Copy` [`Exec`] with the team's authority: its
    /// capability ([`carries_team`](Exec::carries_team), [`team`](Exec::team)
    /// without acquisition, [`can_broadcast`](Exec::can_broadcast)), workspace,
    /// placement queries, pricing and child budgets are those of a token from
    /// `exec`.
    ///
    /// **Setup is deferred to the first parallel entry.** The leadership work a
    /// shared token does at mint (the oversubscription probe of the calling thread
    /// and the members' spin budget) happens here only when the token, a
    /// [`reborrow`](Exec::reborrow), a [`limit`](Exec::limit) or a child of it
    /// first enters with two or more participants: a `fork` or `fork_sized`
    /// over two or more tasks, a [`for_ranges`](Exec::for_ranges) split into
    /// two or more ranges, a wide [`broadcast`](Exec::broadcast), a wide
    /// [`team`](Exec::team) scope, or an [`external`](Exec::external) call that
    /// lends members. It happens once per token, whichever of them comes first.
    /// A token that only prices, reborrows, narrows, runs inline work or one
    /// task and is dropped does none of it. Placement metadata, the inline pin
    /// of an explicit CPU set ([`PoolBuilder::cpus`](crate::PoolBuilder::cpus))
    /// and the workspace calls the caller makes are unaffected.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use std::sync::atomic::{AtomicUsize, Ordering};
    /// use std::time::Duration;
    ///
    /// let pool = threadteam::Pool::builder().threads(2).acquire_timeout(Duration::from_secs(10)).build()?;
    /// let mut team = pool.into_team(2).expect("an idle pool");
    /// let sum = AtomicUsize::new(0);
    /// {
    ///     let mut exec = team.exec_mut(2);
    ///     // Cheap work: priced, then run inline; no leadership work is done.
    ///     if !exec.may_pay(Duration::from_nanos(1), 1) {
    ///         exec.reborrow().fork(1, |_, _| {
    ///             sum.fetch_add(1, Ordering::Relaxed);
    ///         });
    ///     }
    ///     // The first parallel entry sets the root up, once.
    ///     exec.for_ranges(100, NonZeroUsize::MIN, |r| {
    ///         sum.fetch_add(r.len(), Ordering::Relaxed);
    ///     });
    /// }
    /// assert_eq!(sum.into_inner(), 101);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    ///
    /// The exclusive borrow rules out a second token, of either kind:
    ///
    /// ```compile_fail
    /// let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    /// let mut team = pool.into_team(2).unwrap();
    /// let a = team.exec_mut(2);
    /// let b = team.exec(2); // `team` is mutably borrowed by `a`
    /// drop((a, b));
    /// ```
    ///
    /// ```compile_fail
    /// let pool = threadteam::Pool::builder().threads(2).build().unwrap();
    /// let mut team = pool.into_team(2).unwrap();
    /// let a = team.exec(2);
    /// let b = team.exec_mut(2); // `team` is borrowed by `a`
    /// drop((a, b));
    /// ```
    pub fn exec_mut(&mut self, budget: usize) -> Exec<'_> {
        let budget = budget.clamp(1, self.size().get());
        // No token of this team lives (`&mut self`), so the previous exclusive
        // root's setup, if any, is over.
        self.core.exclusive_budget = budget;
        let _ = self.core.active.take();
        let this = &self.core;
        let auth = TeamAuth {
            // Fixed by the activation (`Exec::activate`); read from it until then.
            over: false,
            lazy: Some(this),
            ..this.auth(budget)
        };
        Exec::from_team(&this.pool, auth, LeaderGuard::Exclusive, false)
    }
}

impl TeamCore {
    /// Number of participants.
    fn size(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.reservation.ids.len() + 1).unwrap_or(NonZeroUsize::MIN)
    }

    /// The root setup of an exclusive token ([`exec_mut`](Team::exec_mut)),
    /// made once: the first call runs `fresh` and the setup, later calls (from
    /// the same root's reborrows, limits and children) read it.
    pub(crate) fn activation(&self, fresh: impl FnOnce()) -> &Activation {
        self.active.get_or_init(|| {
            fresh();
            let over = self.root_setup(self.exclusive_budget);
            Activation {
                over: AtomicBool::new(over),
            }
        })
    }

    /// Records a whole-team scope's pressure on the live exclusive root.
    pub(crate) fn set_exclusive_over(&self, over: bool) {
        if let Some(active) = self.active.get() {
            active.over.store(over, Ordering::Relaxed);
        }
    }

    /// The leadership setup of a root token of `budget` participants: whether its
    /// root scope is oversubscribed, with the members' spin budget set to match.
    /// It makes no affinity call: the placement is the team's.
    ///
    /// The set that decides is the `S` the team was placed in, which the leader's
    /// placement records, and not the one-CPU mask it runs on (threadteam-rs#33,
    /// #49). `Exec::team_with` on the minted token repeats this on the thread that
    /// enters each scope, so a token that travels to a thread with a different CPU
    /// set is paced by that set.
    fn root_setup(&self, budget: usize) -> bool {
        let ids = &self.reservation.ids[..budget - 1];
        let oversubscribed = crate::pin::oversubscribed(budget);
        self.pool
            .awake
            .set_spin_budget(ids, self.pool.awake.spin_budget(oversubscribed));
        oversubscribed
    }

    /// The authority of a root token of `budget` (clamped) participants,
    /// before its leadership setup.
    fn auth(&self, budget: usize) -> TeamAuth<'_> {
        TeamAuth {
            awake: &self.pool.awake,
            ids: &self.reservation.ids[..budget - 1],
            policy: self.policy,
            over: false,
            // Fixed when the team was made; every token reads it at dispatch.
            placement: Some(&self.placement),
            // Read from `placement` while it is set.
            lead_node: crate::pin::NO_NODE,
            owner: self.owner,
            ws: Some(crate::workspace::WsCtx {
                store: &self.workspace,
                lead_uid: 0,
                depth: 0,
            }),
            lazy: None,
        }
    }

    fn token(&self, budget: usize) -> Exec<'_> {
        let budget = budget.clamp(1, self.size().get());
        // The shared path sets the root up eagerly, at mint.
        let over = self.root_setup(budget);
        let auth = TeamAuth {
            over,
            ..self.auth(budget)
        };
        Exec::from_team(&self.pool, auth, LeaderGuard::Shared(&self.gate), true)
    }
}

impl fmt::Debug for Team {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Team").field("size", &self.size()).finish()
    }
}
