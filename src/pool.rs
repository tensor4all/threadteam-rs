//! The pool type and its builder.

use crate::awake::Awake;
use crate::cost::DispatchCosts;
use crate::error::Error;
use crate::places::{DomainLevel, Places, ProcBind};
use crate::policy::{Qos, WaitPolicy};
use crate::topology::{CoreId, Topology};
use core::fmt;
use core::num::NonZeroUsize;
use core::sync::atomic::Ordering;
use core::time::Duration;
use std::sync::Arc;

/// Default worker stack size: 16 MiB.
///
/// Sized for the recursive LU and divide-and-conquer providers that run on pool
/// workers; the same value tenferro-rs used for its own pool preset.
const DEFAULT_STACK_BYTES: usize = 16 << 20;

/// Default time an acquisition waits for idle workers to wake: 2 ms.
const DEFAULT_ACQUIRE_TIMEOUT: Duration = Duration::from_millis(2);

/// Default spin budget of a wait, in polls (one PAUSE, or YIELD on aarch64,
/// per poll); see `docs/design/waiting.md`. 300000 on x86-64, libgomp's default
/// `GOMP_SPINCOUNT` ("about 3 ms"; about 7 ms at the 24 ns per poll measured on
/// Zen 3, EPYC 7713P; longer on Intel cores whose PAUSE is slower). With it a
/// team called again 10 ms later on a quiet host starts as fast as 0.1.3
/// (evo); 12288 polls (about 300 µs) made that first section 10.8x slower,
/// because the members had gone to sleep. On aarch64 a YIELD is much cheaper
/// than a PAUSE; 2^21 aims at the same order of time and is not measured yet.
const SPIN_POLLS_DEFAULT: u32 = if cfg!(target_arch = "aarch64") {
    1 << 21
} else {
    300_000
};

/// A fixed set of worker threads that [`Exec`](crate::Exec) tokens place work on.
///
/// `Pool` is the only way to make a pool. It wraps the scheduler privately: no
/// scheduler type appears in any signature, there is no constructor from an
/// external pool and no accessor returning one. The pool's owner keeps the
/// `Pool` and mints tokens from it with [`Exec::new`](crate::Exec::new).
///
/// A `Pool` is a unique owner: it is not `Clone` and no method returns a second
/// handle. An engine that wants reserved, always-awake members moves the pool
/// into a [`Team`](crate::Team) with [`into_team`](Pool::into_team); the team owns
/// the pool from then on (and gives it back with
/// [`Team::into_pool`](crate::Team::into_pool)). Sharing a pool between several
/// callers stays outside this crate (for example behind an `Arc` held by the
/// caller), where each call acquires its members with
/// [`Exec::team`](crate::Exec::team) or uses plain tokens.
///
/// Dropping a `Pool` (or the `Team` that owns it) ends its team members. What
/// happens to the worker threads depends on how the pool was built:
///
/// * A pool with a [`thread_name`](PoolBuilder::thread_name), an
///   [`on_start`](PoolBuilder::on_start) hook, a
///   [`stack_size`](PoolBuilder::stack_size) or a [`qos`](PoolBuilder::qos) of
///   its own has **dedicated** workers: the drop shuts them down and joins
///   them, so when `drop` returns every worker thread has exited and its
///   thread-local destructors (including state set up by the hook) have run.
/// * A pool with the default thread settings has **shared** workers: the drop
///   waits until its members left, then keeps the idle workers in a
///   process-wide cache, keyed by width. The next `build` of a default pool of
///   the same width takes them instead of starting threads, and gives each
///   worker the calling thread's CPU set. A cached set of workers belongs to
///   one pool at a time. The cache holds at most as many threads as the
///   larger of the available parallelism and the widest pool built so far;
///   the oldest entries beyond that are joined.
///
/// Without the `parallel` feature there are no workers and nothing is joined.
///
/// A pool dropped from one of its own workers cannot wait for itself: that drop
/// signals shutdown and returns without joining, so the workers exit shortly
/// after instead of before the return. Drop the pool from a plain thread when
/// the guarantee matters.
///
/// # Examples
///
/// ```
/// use threadteam::Pool;
///
/// let pool = Pool::builder().threads(2).thread_name(|i| format!("w{i}")).build()?;
/// assert!(pool.width().get() <= 2);
/// # Ok::<(), threadteam::Error>(())
/// ```
pub struct Pool {
    /// `None` only inside `drop`, which moves the workers to the cache.
    #[cfg(feature = "parallel")]
    workers: Option<Workers>,
    /// Default thread settings: the workers go to the cache on drop.
    #[cfg(feature = "parallel")]
    shared: bool,
    pub(crate) width: NonZeroUsize,
    pub(crate) awake: Arc<Awake>,
    /// The machine set by [`PoolBuilder::topology`]; `None` reads the host's
    /// on the first [`Pool::topology`] call. Boxed: a `Pool` travels inside
    /// error values (`IntoTeamError`) and stays small.
    topology: Option<Box<Topology>>,
    /// The per-level placement settings (`places`, `proc_bind`,
    /// `auto_domain`). Boxed for the same reason as `topology`.
    levels: Box<Levels>,
    /// `PoolBuilder::workspace_limit`.
    workspace_limit: Option<usize>,
}

/// The per-level placement settings of a pool (threadteam-rs#88 §2, §3, §7).
/// Read back, and read by a root scope's pin (`domain_map::Placer`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Levels {
    places: Box<[Places]>,
    proc_bind: Box<[ProcBind]>,
    auto_domain: DomainLevel,
}

impl Levels {
    fn new() -> Self {
        Levels {
            places: Box::new([Places::Threads]),
            proc_bind: Box::new([ProcBind::Auto, ProcBind::Close]),
            auto_domain: DomainLevel::NumaDomain,
        }
    }
}

impl Pool {
    /// The private Rayon pool.
    #[cfg(feature = "parallel")]
    pub(crate) fn inner(&self) -> &rayon::ThreadPool {
        match &self.workers {
            Some(w) => &w.inner,
            None => unreachable!("the workers leave the pool only in drop"),
        }
    }

    /// Starts configuring a pool.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).build()?;
    /// assert_eq!(pool.width().get(), 1);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn builder() -> PoolBuilder {
        PoolBuilder::new()
    }

    /// Number of worker threads, the largest budget a token can have.
    ///
    /// Without the `parallel` feature this is always 1.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).build()?;
    /// assert_eq!(pool.width().get(), 1);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn width(&self) -> NonZeroUsize {
        self.width
    }

    /// The pool-wide default [`WaitPolicy`] of idle team members.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// let pool = threadteam::Pool::builder()
    ///     .threads(1)
    ///     .idle_spin(Duration::from_millis(5))
    ///     .build()?;
    /// assert_eq!(pool.wait_policy().idle_spin(), Duration::from_millis(5));
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn wait_policy(&self) -> WaitPolicy {
        self.awake.defaults
    }

    /// Asks idle team members to return their threads to Rayon now.
    ///
    /// Members that are idle leave at once; members that are reserved leave
    /// when their reservation ends, so this never revokes a live
    /// [`TeamExec`](crate::TeamExec). The call does not wait for anything,
    /// so it is safe to make from inside a reservation. A team acquired later
    /// starts its members afresh.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(2).build()?;
    /// pool.release_idle(); // nothing resident: no effect
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn release_idle(&self) {
        self.awake.release_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// The [`DispatchCosts`] of this pool's tokens: the built ones, with the
    /// team row an [`Exec::calibrate_dispatch_costs`](crate::Exec::calibrate_dispatch_costs)
    /// installed, if one did.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{DispatchCosts, Pool};
    /// let pool = Pool::builder().threads(1).build()?;
    /// assert_eq!(pool.dispatch_costs(), DispatchCosts::host_default());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn dispatch_costs(&self) -> DispatchCosts {
        self.awake.dispatch_costs()
    }

    pub(crate) fn workspace_limit(&self) -> Option<usize> {
        self.workspace_limit
    }

    /// The machine of this pool: the one given to [`PoolBuilder::topology`],
    /// else the host's ([`Topology::detect`], read once per process on the
    /// first call).
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).build()?;
    /// assert!(pool.topology().node_count() >= 1);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn topology(&self) -> &Topology {
        match &self.topology {
            Some(topology) => topology,
            None => detected(),
        }
    }

    /// The place kind of each nesting level ([`PoolBuilder::places`];
    /// `[Places::Threads]` by default).
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Places, Pool};
    ///
    /// let pool = Pool::builder().threads(1).build()?;
    /// assert_eq!(pool.places(), &[Places::Threads]);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn places(&self) -> &[Places] {
        &self.levels.places
    }

    /// The `proc_bind` policy of each nesting level
    /// ([`PoolBuilder::proc_bind`]; `[ProcBind::Auto, ProcBind::Close]` by
    /// default).
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Pool, ProcBind};
    ///
    /// let pool = Pool::builder().threads(1).build()?;
    /// assert_eq!(pool.proc_bind(), &[ProcBind::Auto, ProcBind::Close]);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn proc_bind(&self) -> &[ProcBind] {
        &self.levels.proc_bind
    }

    /// The level [`ProcBind::Auto`] tests against
    /// ([`PoolBuilder::auto_domain`]; [`DomainLevel::NumaDomain`] by default).
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{DomainLevel, Pool};
    ///
    /// let pool = Pool::builder().threads(1).build()?;
    /// assert_eq!(pool.auto_domain(), DomainLevel::NumaDomain);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn auto_domain(&self) -> DomainLevel {
        self.levels.auto_domain
    }

    /// Root team scopes of this pool that placed nobody because a participant
    /// would have shared a CPU: the calling thread's CPU set had fewer CPUs
    /// than the team had participants, or a place (of a coarse
    /// [`Places`] kind) had fewer CPUs than the participants assigned to it.
    ///
    /// Such a scope runs with the scheduler's placement, as with
    /// a level-0 `ProcBind::Unpinned`; members never wrap around the set
    /// (participants stacked on one CPU measured slower than one thread). A
    /// non-zero count means the caller asked for a wider team than its mask
    /// allows, which is the case to fix on the caller's side (a wider
    /// `taskset`, or a narrower team). Always zero for a pool with pinning off
    /// and off Linux. Counts since the pool was built; a [`Team`](crate::Team)
    /// reads it through [`Team::pool`](crate::Team::pool).
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).build()?;
    /// assert_eq!(pool.pin_skips(), 0);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn pin_skips(&self) -> u64 {
        self.awake.pin_skips.load(Ordering::Relaxed)
    }

    /// The spin budget of this pool's team waits, in polls
    /// ([`PoolBuilder::spin_polls`]).
    pub fn spin_polls(&self) -> u32 {
        self.awake.waits.spin_polls
    }

    /// How often this pool's waits slept since the pool was built: diagnostics
    /// for the wait benchmarks (`docs/design/waiting.md`).
    #[doc(hidden)]
    pub fn wait_counters(&self) -> WaitCounters {
        use core::sync::atomic::Ordering::Relaxed;
        let w = &self.awake.waits;
        WaitCounters {
            join_sleeps: w.join_sleeps.load(Relaxed),
            barrier_sleeps: w.barrier_sleeps.load(Relaxed),
            member_parks: w.member_parks.load(Relaxed),
        }
    }

    /// Number of workers currently kept awake as team members, reserved or
    /// idle. Zero once idle members returned to Rayon. A diagnostic: the value
    /// can change at any moment.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(2).build()?;
    /// assert_eq!(pool.resident_members(), 0);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn resident_members(&self) -> usize {
        self.awake.resident()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // Idle members leave their loops so that the workers can be joined.
        self.awake.shutdown.store(true, Ordering::Release);
        #[cfg(feature = "parallel")]
        if let Some(workers) = self.workers.take() {
            // A pool dropped on one of its own workers cannot wait for that
            // worker's member loop: its workers are not reused.
            if self.shared && workers.inner.current_thread_index().is_none() {
                // No member loop of this pool may run on the threads when the
                // next pool takes them.
                let mut nap = crate::awake::Nap::new(self.awake.waits.spin_polls);
                while self.awake.resident() > 0 {
                    nap.poll();
                }
                // A thread whose own mask the system refused is not reused.
                if !self.awake.any_owed() {
                    cache::put(workers);
                }
            }
        }
    }
}

/// A Rayon pool and its threads. Field order matters: `inner` is dropped
/// (shutdown signalled) before `_joiner` waits for the threads.
#[cfg(feature = "parallel")]
struct Workers {
    inner: rayon::ThreadPool,
    _joiner: Joiner,
}

/// Idle shared workers, kept between pools of the same width.
#[cfg(feature = "parallel")]
mod cache {
    use super::Workers;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};

    static IDLE: Mutex<Vec<Workers>> = Mutex::new(Vec::new());
    /// The widest shared pool built so far.
    static WIDEST: AtomicUsize = AtomicUsize::new(0);

    /// Takes the idle workers of a pool of `width` threads, if any are cached.
    pub(super) fn take(width: usize) -> Option<Workers> {
        WIDEST.fetch_max(width, Ordering::Relaxed);
        let mut idle = IDLE.lock().unwrap_or_else(PoisonError::into_inner);
        let at = idle
            .iter()
            .position(|w| w.inner.current_num_threads() == width)?;
        Some(idle.remove(at))
    }

    /// Keeps `workers` for a later pool; joins the oldest entries beyond the
    /// cap (the larger of the available parallelism and the widest pool).
    pub(super) fn put(workers: Workers) {
        let cap = std::thread::available_parallelism()
            .map_or(1, core::num::NonZeroUsize::get)
            .max(WIDEST.load(Ordering::Relaxed));
        let evicted: Vec<Workers> = {
            let mut idle = IDLE.lock().unwrap_or_else(PoisonError::into_inner);
            idle.push(workers);
            let mut total: usize = idle.iter().map(|w| w.inner.current_num_threads()).sum();
            let mut n = 0;
            while total > cap && n + 1 < idle.len() {
                total -= idle[n].inner.current_num_threads();
                n += 1;
            }
            idle.drain(..n).collect()
        };
        // Joined outside the lock.
        drop(evicted);
    }

    /// The widest shared pool built so far (tests).
    #[cfg(test)]
    pub(super) fn widest() -> usize {
        WIDEST.load(Ordering::Relaxed)
    }

    /// Threads currently cached (tests).
    #[cfg(test)]
    pub(super) fn cached_threads() -> usize {
        let idle = IDLE.lock().unwrap_or_else(PoisonError::into_inner);
        idle.iter().map(|w| w.inner.current_num_threads()).sum()
    }
}

/// Worker threads started by shared and dedicated pools since the process
/// started; a diagnostic for the reuse tests and benchmarks.
#[doc(hidden)]
pub fn spawned_workers() -> usize {
    SPAWNED.load(Ordering::Relaxed)
}

static SPAWNED: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// The worker threads of a pool, joined when it is dropped.
#[cfg(feature = "parallel")]
struct Joiner {
    handles: std::sync::Arc<std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>>,
}

#[cfg(feature = "parallel")]
impl Drop for Joiner {
    fn drop(&mut self) {
        let handles = match self.handles.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        };
        let me = std::thread::current().id();
        // A worker of this pool cannot join itself: skip joining entirely.
        if handles.iter().any(|h| h.thread().id() == me) {
            return;
        }
        for handle in handles {
            // A worker that panicked has still exited; nothing to report.
            let _ = handle.join();
        }
    }
}

impl fmt::Debug for Pool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pool").field("width", &self.width).finish()
    }
}

/// Configuration of a [`Pool`].
///
/// # Examples
///
/// ```
/// use threadteam::Pool;
///
/// let pool = Pool::builder()
///     .threads(2)
///     .stack_size(8 << 20)
///     .on_start(|_worker| { /* e.g. pin the thread */ })
///     .build()?;
/// assert!(pool.width().get() >= 1);
/// # Ok::<(), threadteam::Error>(())
/// ```
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub struct PoolBuilder {
    threads: Option<usize>,
    stack_size: usize,
    thread_name: Option<Box<dyn Fn(usize) -> String>>,
    on_start: Option<Box<dyn Fn(usize) + Send + Sync>>,
    wait: WaitPolicy,
    acquire_timeout: Duration,
    qos: Option<Qos>,
    /// `Some` once the owner installed costs (`dispatch_costs`); `None` takes
    /// the host default and leaves the pool open to calibration.
    costs: Option<DispatchCosts>,
    spin_polls: u32,
    topology: Option<Topology>,
    cpus: Option<Vec<CoreId>>,
    levels: Levels,
    workspace_limit: Option<usize>,
}

impl PoolBuilder {
    fn new() -> Self {
        PoolBuilder {
            threads: None,
            stack_size: DEFAULT_STACK_BYTES,
            thread_name: None,
            on_start: None,
            wait: WaitPolicy::DEFAULT,
            acquire_timeout: DEFAULT_ACQUIRE_TIMEOUT,
            qos: None,
            costs: None,
            spin_polls: SPIN_POLLS_DEFAULT,
            levels: Levels::new(),
            topology: None,
            cpus: None,
            workspace_limit: None,
        }
    }

    /// The cap in bytes of the workspace of a [`Team`](crate::Team) made from
    /// this pool, instead of the topology-derived default
    /// (`max(100 MiB, 2 × Σ L3 of the team's domains + 2 × width × L2)`).
    /// [`Team::set_workspace_limit`](crate::Team::set_workspace_limit)
    /// changes it later.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).workspace_limit(1 << 20).build()?;
    /// let team = pool.into_team(1).expect("an idle pool");
    /// assert_eq!(team.workspace_stats().limit, 1 << 20);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn workspace_limit(mut self, bytes: usize) -> Self {
        self.workspace_limit = Some(bytes);
        self
    }

    /// Number of worker threads. Defaults to the available parallelism.
    ///
    /// Zero is rejected by [`build`](Self::build); the pool never falls back to
    /// an environment-dependent default.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Error, Pool};
    ///
    /// assert_eq!(Pool::builder().threads(0).build().unwrap_err(), Error::ZeroThreads);
    /// ```
    #[must_use]
    pub fn threads(mut self, n: usize) -> Self {
        self.threads = Some(n);
        self
    }

    /// Names the workers; the closure receives the worker index.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder()
    ///     .threads(1)
    ///     .thread_name(|i| format!("my-pool-{i}"))
    ///     .build()?;
    /// # let _ = pool;
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn thread_name(mut self, f: impl Fn(usize) -> String + 'static) -> Self {
        self.thread_name = Some(Box::new(f));
        self
    }

    /// Worker stack size in bytes. Defaults to 16 MiB, sized for recursive LU.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).stack_size(4 << 20).build()?;
    /// # let _ = pool;
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn stack_size(mut self, bytes: usize) -> Self {
        self.stack_size = bytes;
        self
    }

    /// Hook run on each worker when it starts, with the worker index.
    ///
    /// Typical use is pinning the worker to a core. The hook is not called
    /// without the `parallel` feature, which starts no workers.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).on_start(|_| {}).build()?;
    /// # let _ = pool;
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn on_start(mut self, f: impl Fn(usize) + Send + Sync + 'static) -> Self {
        self.on_start = Some(Box::new(f));
        self
    }

    /// Default spin time of an unreserved idle team member before it returns
    /// its thread to Rayon. Defaults to 200 ms; zero returns it immediately.
    /// The member also returns once it has polled for the pool's spin budget
    /// ([`spin_polls`](Self::spin_polls)), whichever comes first.
    ///
    /// Operations may override it with [`WaitOverride`](crate::WaitOverride).
    /// A reserved member never leaves on a timeout.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// let pool = threadteam::Pool::builder().threads(2).idle_spin(Duration::ZERO).build()?;
    /// assert_eq!(pool.wait_policy().idle_spin(), Duration::ZERO);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn idle_spin(mut self, spin: Duration) -> Self {
        self.wait = WaitPolicy::new(spin, self.wait.idle_runs_rayon());
        self
    }

    /// Default for whether unreserved idle members run Rayon jobs while they
    /// spin. Defaults to `false`: native team execution keeps them for the
    /// next reservation. `true` is the compatibility mode in which an idle
    /// member serves Rayon work (an acquisition then refuses a member that is
    /// inside such a job instead of waiting for it).
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(2).idle_runs_rayon(true).build()?;
    /// assert!(pool.wait_policy().idle_runs_rayon());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn idle_runs_rayon(mut self, on: bool) -> Self {
        self.wait = WaitPolicy::new(self.wait.idle_spin(), on);
        self
    }

    /// How long [`Exec::team`](crate::Exec::team) waits for idle workers to
    /// wake before it refuses. Defaults to 2 ms.
    ///
    /// This bounds the wait for workers that are *free*; the acquisition does
    /// not wait for a worker that is running a job, it only runs out this
    /// time and refuses. Raise it on a loaded host to reduce spurious refusals.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// let pool = threadteam::Pool::builder()
    ///     .threads(2)
    ///     .acquire_timeout(Duration::from_millis(10))
    ///     .build()?;
    /// # let _ = pool;
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn acquire_timeout(mut self, timeout: Duration) -> Self {
        self.acquire_timeout = timeout;
        self
    }

    /// Scheduling class of the workers (see [`Qos`]).
    ///
    /// Defaults to [`Qos::UserInitiated`] on macOS and to nothing elsewhere.
    /// The calling thread's class is not changed by this crate; an engine that
    /// wants its leading thread raised too calls
    /// [`raise_current_thread_qos`](crate::raise_current_thread_qos) once on it.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Pool, Qos};
    /// let pool = Pool::builder().threads(1).qos(Qos::Default).build()?;
    /// # let _ = pool;
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn qos(mut self, qos: Qos) -> Self {
        self.qos = Some(qos);
        self
    }

    /// Overrides the [`DispatchCosts`] of this pool's tokens.
    ///
    /// Defaults to [`DispatchCosts::host_default`]. The costs feed
    /// [`Exec::dispatch_cost`](crate::Exec::dispatch_cost) and everything built on
    /// it (`pays`, `width_for`); they never change how work is placed. A pool
    /// built with this override keeps the owner's costs:
    /// [`Exec::calibrate_dispatch_costs`](crate::Exec::calibrate_dispatch_costs)
    /// refuses it with
    /// [`CalibrationError::ExplicitCosts`](crate::CalibrationError::ExplicitCosts).
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use std::time::Duration;
    /// use threadteam::{DispatchCosts, DispatchKind, Exec, HostClass, Pool, WidthCosts};
    ///
    /// let costs = DispatchCosts::for_class(HostClass::Generic)
    ///     .with(DispatchKind::Outside, WidthCosts::flat(Duration::from_micros(7)));
    /// let pool = Pool::builder().threads(2).dispatch_costs(costs).build()?;
    /// let exec = Exec::new(&pool, 2)?;
    /// // Without the `parallel` feature the pool has width 1: no section, no cost.
    /// let expected = if pool.width().get() >= 2 { Duration::from_micros(7) } else { Duration::MAX };
    /// assert_eq!(exec.dispatch_cost(NonZeroUsize::new(2).unwrap()), expected);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn dispatch_costs(mut self, costs: DispatchCosts) -> Self {
        self.costs = Some(costs);
        self
    }

    /// Spin budget of a team wait, in polls of one PAUSE (YIELD on aarch64):
    /// how long a reserved member waiting for work, a leader in a section's
    /// join, or a participant in a barrier spins before it yields a few times
    /// and then sleeps until woken (`docs/design/waiting.md`; the shape of
    /// libgomp's `GOMP_SPINCOUNT`). A count, so a waiter that is descheduled
    /// does not spend it while it waits for its CPU. Zero sleeps after the
    /// yields. An oversubscribed scope uses at most 100 polls. It also bounds how
    /// long an idle member released by a team keeps polling before it returns to
    /// Rayon, together with [`idle_spin`](Self::idle_spin).
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(2).spin_polls(4096).build()?;
    /// assert_eq!(pool.spin_polls(), 4096);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn spin_polls(mut self, polls: u32) -> Self {
        self.spin_polls = polls;
        self
    }

    /// The machine this pool places on, instead of the host's
    /// ([`Topology::detect`], read on the first [`Pool::topology`] call).
    ///
    /// Returned by [`Pool::topology`]. Places, `Auto` and the domain map are
    /// classified by it, and a root scope pins by the places it cuts.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Pool, Topology};
    ///
    /// let topology = Topology::detect();
    /// let pool = Pool::builder().threads(1).topology(topology.clone()).build()?;
    /// assert_eq!(pool.topology(), &topology);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn topology(mut self, topology: Topology) -> Self {
        self.topology = Some(topology);
        self
    }

    /// Builds the pool over exactly these CPUs instead of the building thread's
    /// whole affinity mask (threadteam-rs#76): a hard constraint on where
    /// pinned regions place their participants, with the exceptions listed
    /// under *Limits*: a region of one participant runs inline and unpinned,
    /// and a leader whose mask holds none of the CPUs is not pinned.
    ///
    /// Every root region is placed over its leader's mask cut to this set, so
    /// pinned leader and members stay inside it, and [`Pool::topology`]
    /// describes this subset only (the [`Topology`] given to
    /// [`topology`](Self::topology), else the host's, cut to the CPUs): node,
    /// domain and socket counts and [`Topology::nodes`] are those of the
    /// subset. A CPU in the list that the topology does not classify is left
    /// out of [`Topology::nodes`]. A caller that splits a machine hands each
    /// pool its own list. No environment variable is read and no other OS CPU
    /// id is exposed.
    ///
    /// Oversubscription pacing (how members park and a leader waits) still
    /// counts the leader's full mask, not this list.
    ///
    /// Without [`threads`](Self::threads) the pool is as wide as the set (and
    /// no wider than the host's parallelism).
    ///
    /// # Limits
    ///
    /// A region of one participant (width 1) runs inline on its caller and is
    /// pinned to the set too (spec 3.4, "including at width one"): the caller
    /// runs on the lowest CPU of the set its mask holds, its participant place
    /// names that CPU's node and domain, and its own mask is back when the
    /// region ends, on return and on unwind. This covers the inline entries of
    /// a plain token (`fork`, `for_ranges`, `broadcast`, `external`, `team`). A
    /// caller whose mask holds none of the set's CPUs, or is already one CPU, is
    /// not pinned.
    ///
    /// The entries of a [`Team`](crate::Team)'s token pin nobody. A one-slot token
    /// of a team that was placed runs on, and reports, the CPU of the set that the
    /// team gave its leader. **A `Team` of width 1 is not placed on the set**: it
    /// has no worker, its leader stays where the caller put it, and its token
    /// reports no place.
    ///
    /// # Errors
    ///
    /// [`build`](Self::build) fails before starting a thread, with
    /// [`Error::EmptyCpuSet`] for an empty list, [`Error::DuplicateCpu`] for a
    /// repeated CPU, [`Error::CpuOutsideMask`] for a CPU outside the building
    /// thread's mask (checked where the mask can be read, Linux), and
    /// [`Error::ThreadsExceedCpus`] when `threads` is larger than the list.
    /// The members' masks are restored when the pool ends, as without `cpus`.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{CoreId, Error, Pool};
    ///
    /// assert_eq!(Pool::builder().cpus(&[]).build().unwrap_err(), Error::EmptyCpuSet);
    /// let host = threadteam::Topology::detect();
    /// let first: CoreId = host.nodes().next().unwrap().1[0];
    /// let pool = Pool::builder().cpus(&[first]).build()?;
    /// assert_eq!(pool.topology().nodes().count(), 1);
    /// # Ok::<(), Error>(())
    /// ```
    #[must_use]
    pub fn cpus(mut self, cpus: &[CoreId]) -> Self {
        self.cpus = Some(cpus.to_vec());
        self
    }

    /// The place kind of each nesting level: entry `d` gives the places of a
    /// region at depth `d`, and the last entry serves every deeper level, as
    /// with `OMP_PLACES`. Default `[Places::Threads]`: one CPU per place.
    ///
    /// Read back by [`Pool::places`]. The first entry also cuts the places a
    /// root scope pins by: the CPU order is the place assignment of
    /// [`proc_bind`](Self::proc_bind) over the leader's actual mask, an
    /// explicit [`Places::List`] included (threadteam-rs#88).
    ///
    /// # Errors
    ///
    /// [`build`](Self::build) returns [`Error::EmptyLevelList`] when `places`
    /// is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Places, Pool};
    ///
    /// let pool = Pool::builder().threads(1).places(&[Places::Cores]).build()?;
    /// assert_eq!(pool.places(), &[Places::Cores]);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn places(mut self, places: &[Places]) -> Self {
        self.levels.places = places.into();
        self
    }

    /// The `proc_bind` policy of each nesting level: entry `d` places the
    /// participants of a region at depth `d`, and the last entry serves every
    /// deeper level, as with `OMP_PROC_BIND`. Default
    /// `[ProcBind::Auto, ProcBind::Close]`. [`Exec::proc_bind`](crate::Exec::proc_bind)
    /// overrides the entry for one region.
    ///
    /// Read back by [`Pool::proc_bind`]. [`ProcBind::Unpinned`] at level 0 turns
    /// participant pinning off (the root scope places nobody and members keep
    /// the mask they have); every other entry places the participants of a root
    /// team scope inside the calling thread's own mask `S`, never outside it:
    /// the leader on `S[0]`, one CPU of `S` per participant, nothing wraps (a
    /// set smaller than the team places nobody and counts in
    /// [`Pool::pin_skips`]). The CPU order is the place assignment of the
    /// clause over `S` and the first entry of [`PoolBuilder::places`]: a
    /// place is filled in ascending CPU order, one participant per CPU, and a
    /// place with fewer CPUs than its participants places nobody (counted in
    /// [`Pool::pin_skips`] too).
    /// [`ProcBind::Primary`] pins like [`ProcBind::Close`] from the leader's
    /// place (members keep one CPU each; see `docs/design/placement.md`,
    /// "Divergences"). An [`Exec::proc_bind`](crate::Exec::proc_bind) clause
    /// replaces this entry for its own root scope.
    ///
    /// # Errors
    ///
    /// [`build`](Self::build) returns [`Error::EmptyLevelList`] when
    /// `proc_bind` is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Error, Pool, ProcBind};
    ///
    /// let pool = Pool::builder().threads(1).proc_bind(&[ProcBind::Spread, ProcBind::Close]).build()?;
    /// assert_eq!(pool.proc_bind(), &[ProcBind::Spread, ProcBind::Close]);
    /// assert_eq!(Pool::builder().proc_bind(&[]).build().unwrap_err(), Error::EmptyLevelList);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn proc_bind(mut self, proc_bind: &[ProcBind]) -> Self {
        self.levels.proc_bind = proc_bind.into();
        self
    }

    /// The level [`ProcBind::Auto`] tests a region's width against. Default
    /// [`DomainLevel::NumaDomain`]. It changes only what `Auto` tests; the
    /// definition of a domain used for placement reports and working memory
    /// (one last-level-cache sharing set inside one NUMA node) does not change
    /// with it.
    ///
    /// Returned by [`Pool::auto_domain`]. `Auto` is resolved against it, both
    /// in the place map and in the CPU order of a root scope.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{DomainLevel, Pool};
    ///
    /// let pool = Pool::builder().threads(1).auto_domain(DomainLevel::LlCache).build()?;
    /// assert_eq!(pool.auto_domain(), DomainLevel::LlCache);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn auto_domain(mut self, level: DomainLevel) -> Self {
        self.levels.auto_domain = level;
        self
    }

    /// Starts the workers.
    ///
    /// Without the `parallel` feature no thread is started and the pool has
    /// width 1.
    ///
    /// When reusing cached workers (default thread settings, on Linux), `build`
    /// runs one internal Rayon `broadcast` to give each reused worker the
    /// calling thread's CPU set. That call keeps Rayon's stealing wait, so
    /// calling `build` from a worker of another Rayon pool lets that worker
    /// run pending jobs of its own pool while it waits; its internal affinity
    /// update never waits on a job of the caller's pool (exempting its own
    /// closure from the foreign-pool callback-deadlock precondition on
    /// [`Exec`](crate::Exec)), and `build` is not a steady-state entry, so
    /// avoid building default-settings pools repeatedly inside queued jobs of
    /// another Rayon pool.
    ///
    /// # Errors
    ///
    /// [`Error::ZeroThreads`] when `threads(0)` was requested,
    /// [`Error::EmptyLevelList`] when [`places`](Self::places) or
    /// [`proc_bind`](Self::proc_bind) was given an empty list, and
    /// [`Error::PoolBuild`] when the workers cannot be started.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(2).build()?;
    /// assert!(pool.width().get() <= 2);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn build(self) -> Result<Pool, Error> {
        crate::pin::on_callers_set(move || self.build_here())
    }

    fn build_here(self) -> Result<Pool, Error> {
        if self.threads == Some(0) {
            return Err(Error::ZeroThreads);
        }
        if self.levels.places.is_empty() || self.levels.proc_bind.is_empty() {
            return Err(Error::EmptyLevelList);
        }
        self.check_cpus()?;
        if self.pins_by_default()
            && self
                .costs
                .unwrap_or_else(DispatchCosts::host_default)
                .team_row()
                .has_multi_node()
        {
            // Read the host's NUMA node map now (once per process), so a root
            // scope never touches sysfs or allocates for it: a pool whose team
            // row has a multi-node term records the members' nodes by it.
            let _ = crate::pin::host_topology();
        }
        self.build_checked()
    }

    #[cfg(feature = "parallel")]
    fn build_checked(mut self) -> Result<Pool, Error> {
        let n = self.threads.unwrap_or_else(|| {
            let host = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
            self.cpus.as_ref().map_or(host, |c| host.min(c.len()))
        });
        let shared = self.thread_name.is_none()
            && self.on_start.is_none()
            && self.stack_size == DEFAULT_STACK_BYTES
            && self.qos.is_none();
        let workers = match shared.then(|| cache::take(n)).flatten() {
            Some(workers) => {
                // A reused worker takes the caller's CPU set, as a thread the
                // caller spawned would. This uses Rayon's stealing wait
                // (threadteam-rs#90): its closure only sets affinity (never
                // waits on the caller's pool), and `build` is not a
                // steady-state entry.
                if let Some(mask) = crate::pin::read_here() {
                    workers.inner.broadcast(|_| {
                        crate::pin::set_here(&mask);
                    });
                }
                workers
            }
            None => self.spawn(n)?,
        };
        let width =
            NonZeroUsize::new(workers.inner.current_num_threads()).unwrap_or(NonZeroUsize::MIN);
        Ok(Pool {
            workers: Some(workers),
            shared,
            width,
            awake: Arc::new(Awake::new(
                width.get(),
                self.wait,
                self.acquire_timeout,
                self.costs,
                self.pins_by_default(),
                self.placer(),
                self.spin_polls,
            )),
            topology: self.effective_topology().map(Box::new),
            levels: Box::new(self.levels),
            workspace_limit: self.workspace_limit,
        })
    }

    /// Starts `n` new worker threads.
    #[cfg(feature = "parallel")]
    fn spawn(&mut self, n: usize) -> Result<Workers, Error> {
        let handles = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = std::sync::Arc::clone(&handles);
        let qos = self.qos.or(Qos::PLATFORM_DEFAULT);
        let mut builder = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .stack_size(self.stack_size)
            .spawn_handler(move |thread| {
                let mut b = std::thread::Builder::new();
                if let Some(name) = thread.name() {
                    b = b.name(name.to_owned());
                }
                if let Some(size) = thread.stack_size() {
                    b = b.stack_size(size);
                }
                SPAWNED.fetch_add(1, Ordering::Relaxed);
                let handle = b.spawn(move || {
                    if let Some(q) = qos {
                        q.apply_to_current_thread();
                    }
                    thread.run()
                })?;
                match sink.lock() {
                    Ok(mut guard) => guard.push(handle),
                    Err(poisoned) => poisoned.into_inner().push(handle),
                }
                Ok(())
            });
        if let Some(name) = self.thread_name.take() {
            builder = builder.thread_name(name);
        }
        if let Some(hook) = self.on_start.take() {
            builder = builder.start_handler(hook);
        }
        // On failure `builder` drops its handler, but threads already started
        // are signalled by rayon and detached; join them here for determinism.
        let built = builder.build();
        let inner = match built {
            Ok(inner) => inner,
            Err(e) => {
                drop(Joiner { handles });
                return Err(Error::PoolBuild(e.to_string()));
            }
        };
        Ok(Workers {
            inner,
            _joiner: Joiner { handles },
        })
    }

    #[cfg(not(feature = "parallel"))]
    fn build_checked(self) -> Result<Pool, Error> {
        Ok(Pool {
            width: NonZeroUsize::MIN,
            awake: Arc::new(Awake::new(
                1,
                self.wait,
                self.acquire_timeout,
                self.costs,
                self.pins_by_default(),
                self.placer(),
                self.spin_polls,
            )),
            topology: self.effective_topology().map(Box::new),
            levels: Box::new(self.levels),
            workspace_limit: self.workspace_limit,
        })
    }
}

impl PoolBuilder {
    /// Whether level 0 of `proc_bind` pins the participants of a root scope.
    fn pins_by_default(&self) -> bool {
        self.levels.proc_bind.first() != Some(&ProcBind::Unpinned)
    }

    /// How the pool's regions are placed: its topology, the per-level
    /// `places` and `proc_bind` entries, and `auto_domain`.
    fn placer(&self) -> crate::domain_map::Placer {
        let topology = self
            .effective_topology()
            .unwrap_or_else(|| detected().clone());
        let placer = crate::domain_map::Placer::new(
            topology,
            &self.levels.places,
            &self.levels.proc_bind,
            self.levels.auto_domain,
        );
        match &self.cpus {
            Some(cpus) => placer.with_cpus(&Self::ids(cpus)),
            None => placer,
        }
    }

    fn ids(cpus: &[CoreId]) -> Vec<usize> {
        cpus.iter().map(|c| c.get()).collect()
    }

    /// The topology of the pool: the given or detected one, cut to `cpus`
    /// when they are set; `None` reads the host's on demand.
    fn effective_topology(&self) -> Option<Topology> {
        match &self.cpus {
            Some(cpus) => Some(
                self.topology
                    .as_ref()
                    .unwrap_or_else(|| detected())
                    .restricted(&Self::ids(cpus)),
            ),
            None => self.topology.clone(),
        }
    }

    /// Validates the explicit CPU set before anything starts.
    fn check_cpus(&self) -> Result<(), Error> {
        let Some(cpus) = &self.cpus else {
            return Ok(());
        };
        if cpus.is_empty() {
            return Err(Error::EmptyCpuSet);
        }
        let mask = crate::pin::read_here();
        for (i, cpu) in cpus.iter().enumerate() {
            if cpus[..i].contains(cpu) {
                return Err(Error::DuplicateCpu(cpu.get()));
            }
            let outside = cpu.get() >= crate::pin::MAX_CPUS
                || mask
                    .as_ref()
                    .is_some_and(|m| !crate::pin::contains(m, cpu.get()));
            if outside {
                return Err(Error::CpuOutsideMask(cpu.get()));
            }
        }
        match self.threads {
            Some(threads) if threads > cpus.len() => Err(Error::ThreadsExceedCpus {
                threads,
                cpus: cpus.len(),
            }),
            _ => Ok(()),
        }
    }
}

/// The host's topology, detected once per process.
fn detected() -> &'static Topology {
    static HOST: std::sync::OnceLock<Topology> = std::sync::OnceLock::new();
    HOST.get_or_init(Topology::detect)
}

impl fmt::Debug for PoolBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PoolBuilder")
            .field("threads", &self.threads)
            .field("stack_size", &self.stack_size)
            .field("wait", &self.wait)
            .field("acquire_timeout", &self.acquire_timeout)
            .field("proc_bind", &self.levels.proc_bind)
            .finish_non_exhaustive()
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests;

/// Counters of [`Pool::wait_counters`] (a diagnostic for the wait benchmarks).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaitCounters {
    /// Leaders that slept in a section's join.
    pub join_sleeps: u64,
    /// Participants that slept in a barrier.
    pub barrier_sleeps: u64,
    /// Reserved members that parked waiting for work.
    pub member_parks: u64,
}
