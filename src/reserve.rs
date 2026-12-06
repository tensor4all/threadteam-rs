//! [`Team`]: members reserved for the lifetime of an owner.

use crate::awake::Reservation;
use crate::error::Refused;
use crate::exec::{Exec, TeamAuth};
use crate::policy::{WaitOverride, WaitPolicy};
use crate::pool::Pool;
use crate::workspace::{default_limit, WorkspaceStats, WorkspaceStore};
use core::fmt;
use core::num::NonZeroUsize;
use core::time::Duration;
use std::sync::{Condvar, Mutex, PoisonError};
use std::thread::ThreadId;

/// Who currently leads the team: at most one thread at a time.
struct Gate {
    owner: Mutex<Option<ThreadId>>,
    free: Condvar,
}

/// Held by the root token of a [`Team`]; dropping the token hands the
/// leadership to the next waiting thread, and gives the calling thread the CPU
/// set its leader pin took from it (`pin::release`) if the token's sections took
/// one.
pub(crate) struct LeaderGuard<'t> {
    gate: &'t Gate,
    owner: crate::pin::Owner,
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        // On this thread: the pin is recorded in a thread-local placed by the
        // token's own leader. A token dropped on another thread releases nothing,
        // as no section of it pinned that thread.
        crate::pin::release(self.owner);
        *self
            .gate
            .owner
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.gate.free.notify_one();
    }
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
/// * The thread that creates the team leads it: with
///   [`PoolBuilder::proc_bind`](crate::PoolBuilder::proc_bind)
///   on (Linux), and when its CPU set `S` has a CPU for every participant,
///   the leader of a token is pinned onto `S[0]`, the CPU no member takes, from
///   the first outermost section it dispatches without opening a scope (`fork`,
///   `for_ranges`, `broadcast`) or the first scope it opens, **until the token
///   drops**; then the thread has its own mask `S` back (threadteam-rs#77). The
///   entries in between find the leader already home and pin nothing.
///   The members sit on CPUs of `S` other than `S[0]` from the acknowledgement scope of
///   `into_team` until the team is dropped, so each participant is on its own
///   CPU. `into_team` pins nothing: it returns with the calling thread's mask
///   unchanged, and a vendor library or a plain thread started there inherits
///   all of `S` while no token of the team is alive. A token used on another
///   thread places that thread the same way, inside its own mask.
/// * `broadcast` runs on the reserved members (a `fork` child may broadcast
///   too: its members are its own); `can_broadcast` is always true.
/// * `team` returns the carried (sub)team at once, without acquisition.
/// * `external` hands the width as on any token and **lends the token's
///   members to the pool for the call**: they run the pool's Rayon jobs (the
///   library's work) instead of idling, and resume team service when the call
///   returns. A lent job that is still running delays the next section until it
///   finishes.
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
/// `exec` panics in that case. No thread-local state is used.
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
    // Field order matters: the members are released before the pool is dropped.
    /// The CPU no member takes (`pin::Home`), or `0` when the members are not
    /// placed, and the placement they are pinned by (the map the team's tokens
    /// and scopes report). Written by every root scope over the whole budget,
    /// read by the sections and reborrowed scopes of the team's tokens.
    /// Holding it pins nothing.
    placement: crate::pin::TeamHome,
    reservation: Reservation,
    policy: WaitPolicy,
    gate: Gate,
    /// The workspace entries: per-member slots and per-domain panels that
    /// follow placement ([`TeamExec::reserve`](crate::TeamExec::reserve)).
    pub(crate) workspace: WorkspaceStore,
    pool: Pool,
}

/// [`Pool::into_team`] could not reserve the members: the pool is handed back.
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
    /// Why the members could not be reserved.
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
    /// # Errors
    ///
    /// [`IntoTeamError`] when the members could not all be reserved; it gives
    /// the pool back with the [`Refused`] reason so the caller falls back to
    /// plain tokens.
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
        // Nothing is pinned here. The acknowledgement scope below places the
        // members on `S` minus `S[0]` (`domain_map::Placer`) and records `S[0]` in
        // `placement`, so the first outermost entry of a token afterwards puts
        // the leader on that one CPU and holds it there until the token drops
        // (`pin::home_pin`, `pin::release`), while the calling thread keeps its
        // own mask between tokens.
        let team = Team {
            placement: crate::pin::TeamHome::new(),
            reservation,
            policy,
            gate: Gate {
                owner: Mutex::new(None),
                free: Condvar::new(),
            },
            workspace,
            pool: self,
        };
        if width > 1 {
            // Every participant acknowledges on its own thread.
            let mut token = team.exec(width);
            let _ = token.team(|mut t| t.acknowledge());
        }
        // The default cap follows the pool's topology (D9): every domain of
        // it, not the domains of any one token's placement.
        let topology = team.pool.topology();
        let domains: Vec<crate::DomainKey> = (0..topology.domain_count())
            .map(crate::DomainKey::from_index)
            .collect();
        team.workspace
            .set_default_limit(default_limit(topology, &domains, width));
        Ok(team)
    }
}

impl Team {
    /// The owned pool, borrowed (for `width`, `resident_members`, or plain
    /// tokens next to the team). It cannot be cloned or moved out of a `&Team`.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// What the team's workspace retains: entries, bytes and the effective cap.
    ///
    /// The cap is `PoolBuilder::workspace_limit` or
    /// [`set_workspace_limit`](Self::set_workspace_limit) when given, else
    /// `max(100 MiB, 2 × Σ L3 of the team's domains + 2 × width × L2)`
    /// from the pool's [`Topology`](crate::Topology) (an unknown cache size
    /// counts as zero).
    pub fn workspace_stats(&self) -> WorkspaceStats {
        self.workspace.stats()
    }

    /// Sets the workspace cap. A cap below the retained bytes first frees the
    /// idle entries (all of them: `&mut self` means no reservation is live).
    pub fn set_workspace_limit(&mut self, bytes: usize) {
        self.workspace.set_limit(bytes);
    }

    /// Frees every workspace entry and keeps the configured cap.
    pub fn clear_workspace(&mut self) {
        self.workspace.clear();
    }

    /// Test support: the OS allocation after `n` more successful ones fails
    /// (`None`: no injection).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_workspace_alloc_after(&self, n: Option<usize>) {
        self.workspace.fail_after(n);
    }

    /// Releases the members and gives the pool back.
    pub fn into_pool(self) -> Pool {
        let Team {
            reservation, pool, ..
        } = self; // the workspace pages go with the rest
        drop(reservation);
        pool
    }

    /// The reserved member slots (tests).
    #[cfg(all(test, feature = "parallel", target_os = "linux"))]
    pub(crate) fn reservation_ids(&self) -> &[usize] {
        &self.reservation.ids
    }

    /// Number of participants: the leader plus the reserved members.
    pub fn size(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.reservation.ids.len() + 1).unwrap_or(NonZeroUsize::MIN)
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
        let me = std::thread::current().id();
        let mut owner = self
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
                        .gate
                        .free
                        .wait(owner)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
        *owner = Some(me);
        drop(owner);
        self.token(budget)
    }

    /// Like [`exec`](Team::exec) without waiting.
    ///
    /// # Errors
    ///
    /// [`Refused::Busy`] when a token of this team lives, on this thread or another.
    pub fn try_exec(&self, budget: usize) -> Result<Exec<'_>, Refused> {
        let mut owner = self
            .gate
            .owner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if owner.is_some() {
            return Err(Refused::Busy);
        }
        *owner = Some(std::thread::current().id());
        drop(owner);
        Ok(self.token(budget))
    }

    fn token(&self, budget: usize) -> Exec<'_> {
        let budget = budget.clamp(1, self.size().get());
        let ids = &self.reservation.ids[..budget - 1];
        // The leader's pin is the token's, not the section's: the first outermost
        // section or scope of this token pins it (`pin::home_pin`, `pin_scope`) and
        // records it under `owner`, and dropping the token gives the calling thread
        // its own set back (`pin::release`). So the leader lands on `S[0]` once and
        // stays off the CPUs its members hold until the token ends
        // (threadteam-rs#77). Nothing is pinned here, so a thread that creates a
        // team keeps its whole set for the vendor code that builds a thread pool
        // from it (#52).
        let owner = if self.size().get() > 1 {
            crate::pin::next_owner()
        } else {
            crate::pin::NO_OWNER
        };
        // Root-scope entry of the token: `exec` is serialized (one leader at a
        // time), so the calling thread's CPU set decides here whether the scope
        // is oversubscribed. When it is, the members' waits get the throttled
        // spin budget; otherwise the pool's. `Exec::team_with` on the minted token repeats
        // this on the thread that enters each scope, so a token that travels to
        // a thread with a different CPU set is paced by that set. This mint takes
        // no pin, so the set it measures is the mask the calling thread has: `S`,
        // or a narrower mask the caller gave it. `exec` panics when this thread
        // already holds a token of the team, so the mask is never `{S[0]}` of
        // another token of the same team.
        let oversubscribed = crate::pin::oversubscribed(budget);
        self.pool
            .awake
            .set_spin_budget(ids, self.pool.awake.spin_budget(oversubscribed));
        let auth = TeamAuth {
            awake: &self.pool.awake,
            ids,
            policy: self.policy,
            over: oversubscribed,
            reserved: self.reservation.ids.len(),
            // The team's placement, shared: a whole-team scope of this token
            // may replace it, and every token reads it at dispatch.
            placement: Some(&self.placement),
            // Read from `placement` while it is set.
            lead_node: crate::pin::NO_NODE,
            owner,
            ws: Some(crate::workspace::WsCtx {
                store: &self.workspace,
                lead_uid: 0,
                depth: 0,
            }),
        };
        Exec::from_team(
            &self.pool,
            auth,
            LeaderGuard {
                gate: &self.gate,
                owner,
            },
        )
    }
}

impl fmt::Debug for Team {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Team").field("size", &self.size()).finish()
    }
}
