//! The pool type and its builder.

use crate::awake::Awake;
use crate::cost::DispatchCosts;
use crate::domain_map::DomainMap;
use crate::error::Error;
use crate::pin::PinStrategy;
use crate::places::{DomainLevel, Partition, PlaceList, Places, ProcBind};
use crate::policy::{Qos, WaitPolicy};
use crate::topology::Topology;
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

/// Whether a pool pins the members of a root team scope by default.
///
/// The one switch for the default of [`PoolBuilder::pin_participants`]: **on**.
///
/// An unpinned team is not a configuration the tensor4all stack ships: left to
/// the scheduler, members of a team stack on one CPU and the call runs at the
/// one-thread time or worse. Measured twice: broccoli (EPYC 7702P, `qr_factor`
/// 512 at 16 threads, tensor4all/faer#107) had 11 of 20 processes slow unpinned
/// and 0 of 20 with the participants placed; evo2 (Ryzen AI MAX+ 395, two L3
/// domains, LU f64 at 11 and 14 threads) stalled by 3 ms scheduler slices in a
/// fraction of the processes unpinned and in none with placement. A default of
/// off only guaranteed that every caller who did not know about the switch got
/// the stalling configuration. The reasons it used to be off, and why they no
/// longer hold:
///
/// * *It fights the caller's `taskset`.* It does not: the team is placed inside
///   the calling thread's own mask `S` and never outside it, and the leader's
///   mask is `S` again when the scope has closed (it is `{S[0]}` while it is open).
/// * *It confines a vendor thread team a member creates.* That is the
///   [`Exec::external`](crate::Exec::external) path, which restores the
///   member's own mask before the vendor call, and the leader (the thread
///   engines call vendor libraries from) widens itself to `S` for the call with
///   [`TeamExec::external`](crate::TeamExec::external).
/// * *It takes CPUs away from other users of the process.* It still can: a
///   placed member owns its CPU of `S` while the scope runs. That is bounded by
///   `S` (nothing outside the caller's mask is ever used) and by the rule that a
///   set too small for the team places nobody (counted by
///   [`Pool::pin_skips`]); a pool that shares its CPUs with other work on
///   purpose turns it off with `pin_participants(false)`.
///
/// libgomp, libomp, OpenBLAS and faer leave threads unpinned unless asked; this
/// crate differs on purpose, for the measurements above.
const PIN_PARTICIPANTS_DEFAULT: bool = true;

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
}

/// The per-level placement settings of a pool (threadteam-rs#88 §2, §3, §7).
/// Stored and read back; placement does not read them yet.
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

    /// Whether the pool places the participants of a root team scope (see
    /// [`PoolBuilder::pin_participants`]); the leader is pinned to `S[0]`, for the
    /// scope of a plain token and for the life of a [`Team`](crate::Team) token.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).build()?;
    /// assert!(pool.pin_participants()); // on by default
    /// let pool = threadteam::Pool::builder().threads(1).pin_participants(false).build()?;
    /// assert!(!pool.pin_participants());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn pin_participants(&self) -> bool {
        self.awake.pin
    }

    /// The machine of this pool: the one given to [`PoolBuilder::topology`],
    /// else the host's ([`Topology::detect`], read once per process on the
    /// first call).
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).build()?;
    /// assert!(!pool.topology().numa_domains().is_empty());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn topology(&self) -> &Topology {
        static HOST: std::sync::OnceLock<Topology> = std::sync::OnceLock::new();
        match &self.topology {
            Some(topology) => topology,
            None => HOST.get_or_init(Topology::detect),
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

    /// The domain map of a root region of `width` participants placed by
    /// `proc_bind` over the first level of [`Pool::places`], the leader on the
    /// place of the first CPU (v1 specification §3.3). Cold path: it allocates
    /// the map once; reading the map does not allocate.
    ///
    /// The places are cut from the CPUs of [`Pool::topology`]. `Unpinned`
    /// yields one unknown domain. `None` when `width` is zero, when the places
    /// do not resolve. [`ProcBind::Auto`] is resolved first, by
    /// [`Pool::auto_domain`], into `Close` or `Spread` over the whole list
    /// (see its documentation); the map describes that concrete binding.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{Pool, ProcBind};
    ///
    /// let pool = Pool::builder().threads(1).build()?;
    /// let map = pool.domain_map(2, ProcBind::Unpinned).unwrap();
    /// assert_eq!(map.width(), 2);
    /// assert!(map.participant(0).unwrap().domain.is_unknown());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn domain_map(&self, width: usize, proc_bind: ProcBind) -> Option<DomainMap> {
        if width == 0 {
            return None;
        }
        if proc_bind == ProcBind::Unpinned {
            return Some(DomainMap::unknown(width));
        }
        let list = self.level_list(0)?;
        let parent = (0..list.len()).find(|&i| list.place(i).contains(&0))?;
        self.placed_map(width, proc_bind, 0, &list, list.full(), parent)
    }

    /// The places of nesting level `depth`: entry `depth` of
    /// [`Pool::places`], the last entry serving every deeper level.
    pub(crate) fn level_list(&self, depth: usize) -> Option<Arc<PlaceList>> {
        let places = &self.levels.places;
        let kind = places.get(depth).or_else(|| places.last())?;
        let topology = self.topology();
        kind.resolve(topology, topology.cpus()).ok().map(Arc::new)
    }

    /// The `proc_bind` clause of nesting level `depth`, with the same
    /// last-entry rule.
    pub(crate) fn level_bind(&self, depth: usize) -> Option<ProcBind> {
        let binds = &self.levels.proc_bind;
        binds.get(depth).or_else(|| binds.last()).copied()
    }

    /// The map of `width` participants placed by `proc_bind` inside
    /// `partition` of `list` (the places of level `depth`), the parent on
    /// place `parent`.
    pub(crate) fn placed_map(
        &self,
        width: usize,
        proc_bind: ProcBind,
        depth: usize,
        list: &Arc<PlaceList>,
        partition: Partition,
        parent: usize,
    ) -> Option<DomainMap> {
        if width == 0 {
            return None;
        }
        if proc_bind == ProcBind::Unpinned {
            return Some(DomainMap::unknown(width));
        }
        let topology = self.topology();
        let mask = topology.cpus();
        let policy = proc_bind.resolve(
            self.levels.auto_domain,
            topology,
            mask,
            list,
            partition,
            parent,
            width,
        )?;
        DomainMap::build_in(
            topology, mask, list, depth, policy, partition, parent, width,
        )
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

    /// The placement strategy of this pool's pinned teams
    /// ([`PoolBuilder::pin_strategy`]; [`PinStrategy::Spread`] by default).
    /// Reported whether or not pinning is on.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(1).build()?;
    /// assert_eq!(pool.pin_strategy(), threadteam::PinStrategy::Spread);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn pin_strategy(&self) -> PinStrategy {
        self.awake.pin_strategy
    }

    /// Root team scopes of this pool that placed nobody because the calling
    /// thread's CPU set had fewer CPUs than the team had participants.
    ///
    /// Such a scope runs with the scheduler's placement, as with
    /// [`PoolBuilder::pin_participants`] off; members never wrap around the set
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
                let mut spins = 0u32;
                while self.awake.resident() > 0 {
                    if spins < 64 {
                        spins += 1;
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
                cache::put(workers);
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
    pin_participants: bool,
    pin_strategy: PinStrategy,
    spin_polls: u32,
    topology: Option<Topology>,
    levels: Levels,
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
            pin_participants: PIN_PARTICIPANTS_DEFAULT,
            pin_strategy: PinStrategy::Spread,
            spin_polls: SPIN_POLLS_DEFAULT,
            levels: Levels::new(),
            topology: None,
        }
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

    /// Places the participants of a root team scope on the calling thread's CPU
    /// set. **On by default** (see the reasons below); `false` turns it off for
    /// this pool. Linux only, where it does something.
    ///
    /// With it on, the leader of a root team scope
    /// ([`Exec::team`](crate::Exec::team), or the root token of a
    /// [`Team`](crate::Team)) reads **its own** affinity mask `S` with
    /// `sched_getaffinity`, then:
    ///
    /// * the leader pins itself onto `S[0]`: one `sched_setaffinity` at scope
    ///   entry and one at scope exit (which also runs on unwind) giving it `S`
    ///   back for a plain pool token, and for the whole life of a
    ///   [`Team`](crate::Team) token, whose first entry takes that pin and whose
    ///   drop gives `S` back. Inside the scope nothing checks and nothing moves
    ///   the leader before a section — and neither does a section of a token
    ///   that already holds the pin, which reads the mask, finds `{S[0]}` and
    ///   skips both writes (threadteam-rs#77);
    /// * every member pins itself with `sched_setaffinity` onto one CPU of `S`
    ///   other than `S[0]`, no two on one CPU. Which CPUs is the
    ///   [`pin_strategy`](Self::pin_strategy): by default round-robin over the
    ///   NUMA nodes `S` spans ([`PinStrategy::Spread`]); with
    ///   [`PinStrategy::Pack`], member `k` (participant `k`, counting the
    ///   leader as 0) onto the `k`-th set CPU of `S`.
    ///
    /// **Nothing wraps.** When `S` has fewer CPUs than the team has
    /// participants, nobody is placed: the scope runs with the scheduler's
    /// placement, members that an earlier scope of a persistent team pinned
    /// restore their own masks, and [`Pool::pin_skips`] counts the scope.
    /// Participants stacked on one CPU measured slower than the scheduler's
    /// placement and slower than one thread (evo2, LU f64 512 with 8
    /// participants wrapped onto one CPU: 3.1 ms against 0.89 ms unpinned and
    /// 1.7 ms on one thread), so a team that cannot be placed is not placed
    /// badly.
    ///
    /// **The leader is pinned for a scope, or for the life of a team token, and
    /// widened for vendor calls.** A vendor library
    /// (OpenMP, OpenBLAS, a LAPACK provider) creates its thread team from the
    /// thread that calls it, and a team created from a one-CPU thread silently
    /// confines the whole provider team to that CPU — measured at 3-20x slower
    /// dgemm and LU at 4 threads. So a leader that calls such a library does it
    /// through [`TeamExec::external`](crate::TeamExec::external), which sets its
    /// mask to `S` for that call and back to `{S[0]}` when it returns (two
    /// `sched_setaffinity` calls per call, paid every time, inside the timed
    /// region; a refused syscall leaves the thread as it was). A member that
    /// makes such a call uses [`Exec::external`](crate::Exec::external), which
    /// restores the member's own mask. A scope with no vendor call pays nothing.
    /// A plain pool token's leader has its whole mask outside a scope, so a
    /// vendor call there needs no widening; the leader of a live
    /// [`Team`](crate::Team) token is on `{S[0]}` between its sections as well and
    /// does need it (or the token dropped first, threadteam-rs#77).
    ///
    /// A member saves its previous mask in its own slot and restores it
    /// *itself* before it stops being reserved: before it returns to Rayon, and
    /// before its thread serves work that is not its team's — while it is lent
    /// by [`Exec::external`](crate::Exec::external), and when it runs such work
    /// itself (a member that leads a `fork` child and calls `external`). No
    /// thread ever changes another thread's affinity.
    ///
    /// # What it is for
    ///
    /// It keeps the participants of a team apart. Measured on broccoli (16 threads on
    /// 16 allowed CPUs, 20 processes, tensor4all/faer#107): with the scheduler
    /// free to place the threads, 11 of 20 processes ran a `qr_factor` 512 at
    /// the one-thread time, with 92 % of the samples showing two runnable team
    /// threads on one CPU; with the participants pinned, 0 of 20 did, and no
    /// sample was stacked. Giving the team one spare CPU did not help (7 of 20
    /// slow). On evo2 (two L3 domains, LU f64 at 11 and 14 threads) unpinned
    /// teams stalled by 3 ms scheduler slices; pinning only the members and
    /// leaving the leader wherever it was put the leader on a member's CPU in
    /// 74-94 % of the samples at 8 threads. Placing the leader on `S[0]` only
    /// when the scope opened, and leaving its mask whole, was not enough: in a
    /// long scope with serial leader work between sections (LU f64 4096) the
    /// leader drifted back onto a member's CPU in 90 % of the samples and the
    /// call ran 38x slower. Pinning it to `S[0]` for the scope is the same as
    /// pinning every participant, which measured equal to placing it before
    /// every section; the simpler rule was chosen.
    ///
    /// # Assumptions and limits
    ///
    /// * **Linux only.** The CPU set is a stack `cpu_set_t` and the placement is
    ///   `sched_setaffinity(0, ...)`. On every other target the option is
    ///   accepted and does nothing.
    /// * **The caller's CPU set is the source of placement**, so the caller's
    ///   mask should belong to this team alone. Two teams whose leaders see the
    ///   same mask place their members on the same CPUs; give each team (in
    ///   practice: each process) its own CPU set (`taskset -c`).
    /// * **Best effort.** A refused syscall (a mask larger than `cpu_set_t`, a
    ///   cpuset that changed under us, a CPU offlined) leaves that thread where
    ///   it was; an empty mask pins nobody; a failed pin or restore never fails
    ///   the scope.
    /// * **A pinned member must not create a foreign thread team.** A member
    ///   that calls OpenMP, OpenBLAS or any library that builds its team from
    ///   the calling thread *directly inside a share* confines that library's
    ///   team to one CPU. Call it through
    ///   [`Exec::external`](crate::Exec::external), which restores the member's
    ///   mask first, or turn this option off.
    /// * The members' placement is the team's and outlives a scope; the
    ///   leader's pin is the scope's. A token of a [`Team`](crate::Team) that
    ///   never opens a team scope (`exec.for_ranges(...)` directly) does not
    ///   re-pin the members: they keep the placement of the last whole-team
    ///   root scope (or of `Pool::into_team`), and its leader is placed on the
    ///   CPU that placement left free for each section it dispatches, and for
    ///   nothing else. The placement is changed only by a root scope of a
    ///   token with the whole team's budget: it lasts until such a scope
    ///   re-places the members, or cannot place them and unpins them, or the
    ///   `Team` ends. A root scope of a narrower token runs under the team's
    ///   current placement and changes nothing about it, and its leader goes
    ///   to that placement's home like any other when its own mask holds it. One exception: members lent
    ///   by [`Exec::external`](crate::Exec::external) restore their own masks
    ///   and are not re-pinned until the next whole-team root scope.
    ///
    /// # Why it is on by default
    ///
    /// An unpinned team is the configuration that stalls, so a default of off
    /// gave it to every caller who did not know about this switch. The reasons
    /// it used to be off: it does not fight the caller's `taskset`, because it
    /// never leaves the caller's own mask; it does not confine a vendor team,
    /// because the leader widens itself with
    /// [`TeamExec::external`](crate::TeamExec::external) and a member reaches
    /// vendor code
    /// through [`Exec::external`](crate::Exec::external), which restores the
    /// member's mask first; it does take CPUs of `S` from other users of the
    /// process while a scope runs, bounded by `S` and by the no-wrap rule, so a
    /// pool that shares its CPUs with other work on purpose passes `false`.
    /// libgomp, libomp, OpenBLAS and faer leave threads unpinned unless asked;
    /// this crate differs on purpose.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = threadteam::Pool::builder().threads(2).build()?;
    /// assert!(pool.pin_participants()); // the default
    /// let pool = threadteam::Pool::builder().threads(2).pin_participants(false).build()?;
    /// assert!(!pool.pin_participants());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn pin_participants(mut self, on: bool) -> Self {
        self.pin_participants = on;
        self
    }

    /// Which CPUs of the caller's set `S` the participants of a root team scope
    /// take when [`pin_participants`](Self::pin_participants) is on.
    /// [`PinStrategy::Spread`] by default: participants go round-robin over the
    /// NUMA nodes `S` spans, so a team narrower than `S` is not concentrated on
    /// the lowest nodes. [`PinStrategy::Pack`] is the placement of 0.4 to 0.5,
    /// member `k` on `S[k]`. Under both the leader is on `S[0]`, every
    /// participant has its own CPU of `S`, and nothing wraps; on a one-node mask
    /// they place identically. See [`PinStrategy`] for the trade-off —
    /// fresh destinations are *expected* to favour `Spread` and warm ones
    /// `Pack`, but the table in `docs/design/placement.md` measures only `Pack`
    /// against unpinned placement, so the `Spread` side is a prediction, not a
    /// result.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{PinStrategy, Pool};
    /// let pool = Pool::builder().threads(2).pin_strategy(PinStrategy::Pack).build()?;
    /// assert_eq!(pool.pin_strategy(), PinStrategy::Pack);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    #[must_use]
    pub fn pin_strategy(mut self, strategy: PinStrategy) -> Self {
        self.pin_strategy = strategy;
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
    /// Stored and returned by [`Pool::topology`]; placement does not read it
    /// yet (threadteam-rs#88).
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

    /// The place kind of each nesting level: entry `d` gives the places of a
    /// region at depth `d`, and the last entry serves every deeper level, as
    /// with `OMP_PLACES`. Default `[Places::Threads]`: one CPU per place.
    ///
    /// Stored and returned by [`Pool::places`]; placement does not read it
    /// yet and still follows [`pin_strategy`](Self::pin_strategy)
    /// (threadteam-rs#88).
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
    /// Stored and returned by [`Pool::proc_bind`]; placement does not read it
    /// yet and still follows [`pin_participants`](Self::pin_participants) and
    /// [`pin_strategy`](Self::pin_strategy) (threadteam-rs#88).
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
    /// Stored and returned by [`Pool::auto_domain`]; nothing resolves `Auto`
    /// yet (threadteam-rs#88).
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
        if self.threads == Some(0) {
            return Err(Error::ZeroThreads);
        }
        if self.levels.places.is_empty() || self.levels.proc_bind.is_empty() {
            return Err(Error::EmptyLevelList);
        }
        if self.pin_participants
            && (self.pin_strategy == PinStrategy::Spread
                || self
                    .costs
                    .unwrap_or_else(DispatchCosts::host_default)
                    .team_row()
                    .has_multi_node())
        {
            // Read the NUMA topology now (once per process), so a root scope
            // never touches sysfs or allocates for it: a spreading pool places
            // by it, and a pool whose team row has a multi-node term records
            // the members' nodes by it.
            let _ = crate::pin::host_topology();
        }
        self.build_checked()
    }

    #[cfg(feature = "parallel")]
    fn build_checked(mut self) -> Result<Pool, Error> {
        let n = self
            .threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, NonZeroUsize::get));
        let shared = self.thread_name.is_none()
            && self.on_start.is_none()
            && self.stack_size == DEFAULT_STACK_BYTES
            && self.qos.is_none();
        let workers = match shared.then(|| cache::take(n)).flatten() {
            Some(workers) => {
                // A reused worker takes the caller's CPU set, as a thread the
                // caller spawned would.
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
                self.pin_participants,
                self.pin_strategy,
                self.spin_polls,
            )),
            topology: self.topology.map(Box::new),
            levels: Box::new(self.levels),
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
                self.pin_participants,
                self.pin_strategy,
                self.spin_polls,
            )),
            topology: self.topology.map(Box::new),
            levels: Box::new(self.levels),
        })
    }
}

impl fmt::Debug for PoolBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PoolBuilder")
            .field("threads", &self.threads)
            .field("stack_size", &self.stack_size)
            .field("wait", &self.wait)
            .field("acquire_timeout", &self.acquire_timeout)
            .field("pin_participants", &self.pin_participants)
            .field("pin_strategy", &self.pin_strategy)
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
