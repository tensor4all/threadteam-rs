//! Participant placement on the calling thread's CPU set (on by default).
//!
//! With a pinning level-0 [`PoolBuilder::proc_bind`](crate::PoolBuilder::proc_bind)
//! entry (the default), the leader reads its own affinity mask `S` and places the
//! team inside it, never outside it. That happens **once for a
//! [`Team`](crate::Team), when it is made** (threadteam-rs#154), and once per root
//! scope of a plain pool token:
//!
//! * **The leader is pinned to `S[0]`**: for the life of the `Team` ([`Leads`]), or
//!   for the root scope of a plain token ([`LeaderPin`]); the guard gives `S` back,
//!   also on unwind. The sections and scopes of a team token only read the mask and
//!   find `{S[0]}` ([`home_pin`]), so a fresh token per operation makes no
//!   `sched_setaffinity`. [`widened`], behind `TeamExec::external`, sets the mask to
//!   `S` for the duration of one call and puts `{S[0]}` back when the call returns
//!   or unwinds. A root scope of another pool entered inside that call places this
//!   thread again, on its own home, and the placement before it comes back when
//!   that scope ends (threadteam-rs#54).
//!
//!   What the leader starts while it is pinned inherits `{S[0]}`: threads, vendor
//!   pools and child processes. 0.6.0 to 0.7.6 avoided that by giving `S` back
//!   between tokens (threadteam-rs#52, #77), which cost two system calls per
//!   operation. `Pool::build` is exempt ([`on_callers_set`]).
//! * **Member `k >= 1` pins itself onto `P[k]`**: the `j`-th participant that
//!   `places::assign` puts on a place, over `S`, takes that place's `j`-th CPU
//!   in ascending order, under the region's `proc_bind` clause (else the
//!   pool's first entry) and the pool's first `places` entry
//!   ([`Placer`](crate::domain_map::Placer)). `P[0]` is always `S[0]`, the
//!   leader's home.
//!   With the default `[Auto, Close]` over one-CPU places a team that fits one
//!   NUMA node stays on it (`Close`), a wider one is spread (`Spread`).
//!   `Primary` pins like `Close` from the leader's place. A member saves its
//!   previous mask in its own slot and restores it itself before it stops being
//!   reserved, and while it is lent to foreign work, after which it goes back to its
//!   CPU ([`SavedMask`]).
//! * **No wrapping.** When `S` has fewer CPUs than the team has participants,
//!   or a place has fewer CPUs than the participants assigned to it, nothing is
//!   pinned and the skip is counted ([`Pool::pin_skips`](crate::Pool::pin_skips)). Wrapping would stack
//!   two members on one CPU, which is worse than leaving them to the scheduler.
//!
//! Every affinity change is made by the thread that is being moved, with
//! `sched_setaffinity(0, ...)`, so no thread ever changes another thread's
//! placement and there is no thread-id bookkeeping. Linux only: on other
//! targets the option is accepted and does nothing. Nothing on a scope's path
//! allocates once the placement has been seen: the masks are `cpu_set_t`
//! values on the stack and the placement order is resolved once per distinct
//! input and cached in the pool ([`Placer`](crate::domain_map::Placer)), where
//! the domain map is read from too. The node map for the multi-node cost term is read from sysfs
//! once per process ([`host_topology`]).
//!
//! **A mask is not a provider's thread count.** Widening the leader to `S`
//! ([`widened`], `TeamExec::external`) only decides *where* a vendor library's
//! threads may run; *how many* threads OpenMP, OpenBLAS or MKL starts is their
//! own setting (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
//! or the library's API), not anything this module sets. A provider left at its
//! default may start one thread per CPU of the machine whatever the mask is;
//! one started from a one-CPU thread is confined to that CPU whatever its count
//! is. Both knobs have to be right; see tenferro-rs `PERFORMANCE_TIPS.md`.
//!
//! **Which CPUs, and when they are decided.** The places and the clause come
//! from the pool ([`PoolBuilder::places`](crate::PoolBuilder::places),
//! [`PoolBuilder::proc_bind`](crate::PoolBuilder::proc_bind)) or from an
//! [`Exec::proc_bind`](crate::Exec::proc_bind) clause, classified by the pool's
//! [`Topology`](crate::Topology). The order `P` is looked up by the leader when it
//! places (resolved once per distinct leader mask, clause and width, and cached in
//! the pool); nothing else recomputes it. A coarser place than one CPU (`NumaDomains`, ...)
//! is filled in ascending CPU order, one participant per CPU (#88 §4), so
//! members never stack; a place with fewer CPUs than its participants places
//! nobody, as a too-small `S` does. The NUMA effect is **not verified on this
//! project's hosts**, which all have one NUMA node.
//!
//! The same CPU set decides whether a root scope is *oversubscribed* (see
//! [`available`]): a team of more participants than the caller's set has CPUs
//! parks its members early instead of spinning (see `awake.rs`), and
//! [`oversubscribed`] is what the root-scope entries use. On a leader this
//! crate placed, the caller's set is the `S` it was placed in, not the one-CPU
//! mask it now runs on. An oversubscribed root scope is one whose pin is
//! skipped; the converse fails only for a root scope of another pool entered on
//! a placed leader, which reads the one-CPU mask, places nobody, and is paced
//! by `S`.

#[cfg(target_os = "linux")]
use crate::cpulist::parse_cpulist;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[cfg(target_os = "linux")]
pub(crate) use sys::count;
#[cfg(not(target_os = "linux"))]
#[allow(unused_imports)]
pub(crate) use sys::count;
pub(crate) use sys::{contains, cpus, read_here, subset, CpuMask};

/// Number of CPUs the calling thread's team is spread over: the CPUs a root
/// team scope entered on this thread may place its participants on.
///
/// This is *not* "CPUs in the calling thread's current affinity mask" once
/// this crate has placed the thread. A placed leader (of a
/// [`Team`](crate::Team), or of a root scope) runs on the
/// one CPU `{S[0]}`, but it still leads a team spread over `S`, so the answer
/// is `|S|`, read from the placement this thread records. Answering 1 there
/// marked every token a `Team` mints on its own leader thread as oversubscribed
/// and throttled its members' waits (threadteam-rs#33).
///
/// On any other Linux thread it is the number of CPUs in its affinity mask,
/// i.e. the same set the pin section places participants on. Elsewhere
/// [`std::thread::available_parallelism`]. Zero is never returned.
///
/// The read is memoised per thread ([`AVAILABLE`]). It is a kernel call
/// (`sched_getaffinity` on Linux, `sysconf` then `__sysctl` on macOS, ~216 ns
/// there), and on the macOS host the mint cost this read almost entirely: 216 ns
/// of `Team::try_exec` before, 47 ns after (threadteam-rs#62). A caller that
/// mints once per small operation used to pay a syscall every time.
///
/// The memo is refreshed whenever this crate touches the mask of the calling
/// thread: it is rewritten by [`note_count`] from the pin section of a root
/// scope, which reads the mask in any case, and forgotten by [`set_here`] and
/// [`set_here_to`], that is, by every leader pin, home pin (including the one a
/// narrower root scope takes when the team has a placement), member restore and
/// unpin. A count another library changed therefore survives only until the next
/// of those on that thread: at most a whole-team scope of a team of two or more
/// participants, and often an earlier, narrower one. Three cases have no refresh
/// path at all, so there the count stands until the thread ends: a team of one
/// participant (`pin_scope` needs `size() > 1`), any scope of a pool with
/// participant pinning off, and any platform but Linux, which has no hook here
/// (`available_parallelism` is the boot CPU count on macOS, and a process affinity
/// change made by other code on Windows is not observed).
///
/// A mint reads the mask only on a miss, that is, the first mint on a thread and
/// the first after this crate moved its mask. Every other mint takes the count the
/// thread had when it was minted, so a scope can be paced by a stale count if the
/// mask changed while nothing was placed. That is the cost of not reading on every
/// mint. The count decides the spin budget of a scope: the member waits, and
/// through the same flag the joining leaders and barrier participants
/// (`awake::Section::waiter`). Nothing else.
pub(crate) fn available() -> usize {
    #[cfg(target_os = "linux")]
    if let Some(placed) = PLACED.with(core::cell::Cell::get) {
        let n = count(&placed.wide);
        if n > 0 {
            return n;
        }
    }
    AVAILABLE.with(|memo| {
        let cached = memo.get();
        if cached != 0 {
            return cached;
        }
        let n = unplaced_count();
        memo.set(n);
        n
    })
}

/// The CPU count of the calling thread with nothing placed on it: the CPUs of
/// its affinity mask on Linux, [`std::thread::available_parallelism`]
/// elsewhere. Zero is never returned.
fn unplaced_count() -> usize {
    #[cfg(target_os = "linux")]
    if let Some(set) = read_here() {
        let n = count(&set);
        if n > 0 {
            return n;
        }
    }
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

thread_local! {
    /// The value [`unplaced_count`] last returned on this thread; zero until
    /// the first read. A `Cell` of a plain `usize`, so a mint neither allocates
    /// nor registers a destructor (threadteam-rs#62).
    static AVAILABLE: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Applies `mask` to the calling thread, then forgets [`AVAILABLE`]: the CPU
/// set of the thread has just changed.
pub(crate) fn set_here(mask: &CpuMask) -> bool {
    let moved = sys::set_here(mask);
    if moved {
        AVAILABLE.with(|memo| memo.set(0));
    }
    moved
}

/// Records a CPU count that the calling thread just read for itself, so that
/// the next mint does not read the mask again.
///
/// Called by the pin section of a root scope, which reads the calling thread
/// mask anyway: that read is also the answer [`available`] would give on the
/// same thread, so it replaces the memo (threadteam-rs#62). A mask another
/// library changed while nothing was placed is therefore seen by the scope
/// that opens next, and by every mint after it.
pub(crate) fn note_count(n: usize) {
    if n > 0 {
        AVAILABLE.with(|memo| memo.set(n));
    }
}

/// Pins the calling thread onto `cpu`, then forgets [`AVAILABLE`].
pub(crate) fn set_here_to(cpu: usize) -> bool {
    let moved = sys::set_here_to(cpu);
    if moved {
        AVAILABLE.with(|memo| memo.set(0));
    }
    moved
}

/// Whether a root scope with `participants` participants is oversubscribed: it
/// has more participants than the calling thread's team has CPUs
/// ([`available`]: `|S|` on a placed leader, its mask elsewhere).
///
/// Evaluated on the thread that enters the root scope, whether or not pinning
/// is on. For a [`Team`](crate::Team) that is the thread that mints the root
/// token *and* again the thread that opens each team scope through it, so a
/// token that travels to a thread with a different CPU set is paced by that
/// thread's set.
pub(crate) fn oversubscribed(participants: usize) -> bool {
    crate::probe::hit(crate::probe::Probe::Oversubscribed);
    participants > available()
}

/// The most CPUs a placement can name: the bits of a Linux `cpu_set_t`.
pub(crate) use crate::cpulist::MAX_CPUS;

/// The NUMA node of each CPU, for the multi-node term of a team's dispatch
/// cost (`node_of`); not the placement input, which is the pool's
/// [`Topology`](crate::Topology).
///
/// Built from "node `i` holds these CPUs" lists ([`Topology::from_nodes`]),
/// once per process for the host ([`host_topology`]), or by a test for a
/// synthetic machine.
#[derive(Debug, Default)]
pub(crate) struct Topology {
    /// `node_of[cpu]`, `u16::MAX` for a CPU no node names.
    node_of: Box<[u16]>,
}

impl Topology {
    /// The topology in which `nodes[i]` lists the CPUs of node `i`. A CPU named
    /// twice keeps its last node; CPUs and nodes past [`MAX_CPUS`] are ignored.
    // Only `read_host_topology` (Linux) and the tests call this; the doc link
    // above keeps it named on other targets, where nothing calls it.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn from_nodes(nodes: &[Vec<usize>]) -> Self {
        let width = nodes
            .iter()
            .flatten()
            .copied()
            .filter(|&cpu| cpu < MAX_CPUS)
            .max()
            .map_or(0, |cpu| cpu + 1);
        let mut node_of = vec![u16::MAX; width].into_boxed_slice();
        for (node, cpus) in nodes.iter().enumerate().take(MAX_CPUS) {
            for &cpu in cpus {
                if let Some(slot) = node_of.get_mut(cpu) {
                    *slot = node as u16;
                }
            }
        }
        Topology { node_of }
    }
}

/// The node of a CPU no placement of this crate put a participant on, or whose
/// node the host does not report: skipped when the nodes of a team are counted.
pub(crate) const NO_NODE: u16 = u16::MAX;

/// The NUMA node of `cpu` in the host's topology ([`host_topology`]), or
/// [`NO_NODE`].
pub(crate) fn node_of(cpu: usize) -> u16 {
    host_topology().node_of.get(cpu).copied().unwrap_or(NO_NODE)
}

/// Whether the known nodes among `nodes` (the nodes of a section's leader and
/// members) are two or more: the only distinction the multi-node term of a
/// dispatch cost makes. [`NO_NODE`] entries are skipped; stops at the first
/// node that differs from the first known one.
pub(crate) fn spans_nodes(nodes: impl IntoIterator<Item = u16>) -> bool {
    let mut first = NO_NODE;
    for node in nodes {
        if node == NO_NODE {
            continue;
        }
        if first == NO_NODE {
            first = node;
        } else if node != first {
            return true;
        }
    }
    false
}

/// The host's NUMA topology, read once per process from
/// `/sys/devices/system/node/node*/cpulist`. Empty (no node is known) off Linux
/// and when sysfs does not list the nodes. It only prices a team's nodes
/// (`node_of`); the placement reads the pool's [`Topology`](crate::Topology).
///
/// The first call allocates and reads files; `PoolBuilder::build` makes it for
/// a pool whose team row has a multi-node term, so a root scope never does.
///
/// Tests may pin it ([`set_test_topology`]) to price a synthetic machine.
pub(crate) fn host_topology() -> &'static Topology {
    #[cfg(test)]
    if let Some(topology) = TEST_TOPOLOGY.with(std::cell::Cell::get) {
        return topology;
    }
    static HOST: std::sync::OnceLock<Topology> = std::sync::OnceLock::new();
    HOST.get_or_init(read_host_topology)
}

#[cfg(test)]
std::thread_local! {
    /// The topology [`host_topology`] returns on this thread, once a test sets it.
    /// Thread local so a placement test cannot place another test's team.
    static TEST_TOPOLOGY: std::cell::Cell<Option<&'static Topology>> =
        const { std::cell::Cell::new(None) };
}

/// Makes [`host_topology`] read `topology` on the calling thread instead of the
/// host's node map (which prices a team's nodes). `None` restores the
/// host. Test-only: production always reads the machine it runs on.
///
/// The calling thread is the one that places a root scope
/// (`exec::pin_scope`), so a test that sets this and then enters a team scope
/// drives the real path from the pool's places to the members' CPUs.
#[cfg(test)]
#[cfg_attr(
    not(all(feature = "parallel", target_os = "linux")),
    allow(dead_code) // only the placement test (Linux, `parallel`) sets it
)]
pub(crate) fn set_test_topology(topology: Option<&'static Topology>) {
    TEST_TOPOLOGY.with(|slot| slot.set(topology));
}

#[cfg(target_os = "linux")]
fn read_host_topology() -> Topology {
    let Ok(dir) = std::fs::read_dir("/sys/devices/system/node") else {
        return Topology::default();
    };
    let mut nodes: Vec<Vec<usize>> = Vec::new();
    for entry in dir.flatten() {
        let name = entry.file_name();
        let Some(id) = name
            .to_str()
            .and_then(|n| n.strip_prefix("node"))
            .and_then(|n| n.parse::<usize>().ok())
        else {
            continue;
        };
        if id >= MAX_CPUS {
            continue;
        }
        let Ok(list) = std::fs::read_to_string(entry.path().join("cpulist")) else {
            continue;
        };
        if nodes.len() <= id {
            nodes.resize_with(id + 1, Vec::new);
        }
        nodes[id] = parse_cpulist(&list);
    }
    Topology::from_nodes(&nodes)
}

#[cfg(not(target_os = "linux"))]
fn read_host_topology() -> Topology {
    Topology::default()
}

/// The placement of one root scope: participant `k`'s CPU, for every
/// participant, borrowed from the scope's resolved placement
/// ([`Resolved`](crate::domain_map::Resolved), the same value its domain map
/// is read from). Read by each member in the pin section.
#[derive(Clone, Copy)]
pub(crate) struct Placement<'a>(pub(crate) &'a [u16]);

impl Placement<'_> {
    /// Participant `k`'s CPU, `None` past the placement (never wraps).
    pub(crate) fn get(&self, k: usize) -> Option<usize> {
        self.0.get(k).map(|&c| usize::from(c))
    }
}

/// What a [`Team`](crate::Team) knows of its placement: the leader's [`Home`] and
/// the resolved placement its tokens and scopes report as their map. Written once,
/// when the team is made (or by the scope of a calibration).
pub(crate) struct TeamHome {
    home: core::sync::atomic::AtomicUsize,
    map: std::sync::Mutex<Option<std::sync::Arc<crate::domain_map::Resolved>>>,
}

impl TeamHome {
    pub(crate) const fn new() -> TeamHome {
        TeamHome {
            home: core::sync::atomic::AtomicUsize::new(0),
            map: std::sync::Mutex::new(None),
        }
    }

    /// The team's [`Home`]: `0` when its members are not placed.
    pub(crate) fn home(&self) -> Home {
        self.home.load(Ordering::Relaxed)
    }

    /// The placement the members are pinned by; `None` when they are not.
    pub(crate) fn map(&self) -> Option<std::sync::Arc<crate::domain_map::Resolved>> {
        self.map
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Records a root scope's placement: `None` when it placed nobody.
    pub(crate) fn set(&self, placed: Option<&std::sync::Arc<crate::domain_map::Resolved>>) {
        let home = placed
            .and_then(|r| match r.pin() {
                crate::domain_map::Pin::Cpus(cpus) => Some(home_of(&Placement(cpus))),
                _ => None,
            })
            .unwrap_or(0);
        *self
            .map
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            placed.filter(|_| home != 0).cloned();
        self.home.store(home, Ordering::Relaxed);
    }
}

/// The calling thread's affinity mask as a placement key: the `S` a root
/// scope of a plain token entered here would place its participants in.
/// `None` off Linux or when the mask cannot be read.
pub(crate) fn region_mask() -> Option<crate::domain_map::MaskKey> {
    read_here().map(|set| mask_key(&set))
}

/// `set` as a placement key.
pub(crate) fn mask_key(set: &CpuMask) -> crate::domain_map::MaskKey {
    let mut buf = [0u16; MAX_CPUS];
    let n = cpus(set, &mut buf);
    crate::domain_map::MaskKey::from_cpus(buf[..n].iter().map(|&c| usize::from(c)))
}

/// What a placed root scope remembers about its leader thread: the whole set
/// `S` it started with and the one CPU, `S[0]`, it is pinned to.
#[derive(Clone, Copy)]
struct Placed {
    wide: CpuMask,
    home: usize,
    /// Whose pin this is, which also tells one placement from every other.
    owner: Owner,
    /// A [`Team`](crate::Team) holds the pin ([`Leads::bind`]) until it is
    /// released, not a guard on this thread's stack ([`LeaderPin`]).
    of_team: bool,
}

impl Placed {
    /// Whether the `Team` that held this pin was released, on this thread, while
    /// another placement stood on top of it.
    fn has_ended(&self) -> bool {
        self.of_team && LEADS.with(core::cell::Cell::get) != self.owner
    }
}

/// Whose leader pin a placement is: the id of the [`Team`](crate::Team) that
/// bound its creating thread ([`Leads`]), or the id of one [`LeaderPin`], for the
/// scope or section that took it. Every token of a team carries the team's id and
/// every team scope the id of the pin it stands on, so that they know their
/// leader's pin from a foreign one.
///
/// Ids come from one process-wide counter, so they are never reused: a placement
/// that ended is never taken for a later one.
pub(crate) type Owner = u64;

/// The owner of no placement: a scope or token whose leader nobody pinned.
pub(crate) const NO_OWNER: Owner = 0;

/// A fresh [`Owner`] for one team or one leader pin.
pub(crate) fn next_owner() -> Owner {
    static NEXT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
    // `Relaxed` is enough: the id only has to be unique.
    NEXT.fetch_add(1, Ordering::Relaxed)
}

thread_local! {
    /// The placement of the root scope the calling thread leads, if it is
    /// placed. `const` initialised and `Copy`, so neither access allocates nor
    /// registers a destructor.
    static PLACED: core::cell::Cell<Option<Placed>> = const { core::cell::Cell::new(None) };
    /// The owner of the live [`Team`](crate::Team) with workers that was created on
    /// this thread, pinned or not (`Leads`); `NO_OWNER` for none. A `Cell` of an
    /// integer: no allocation, no destructor.
    static LEADS: core::cell::Cell<Owner> = const { core::cell::Cell::new(NO_OWNER) };
    /// How many leader pins this thread has taken (`leader_pins`, tests only).
    /// Per thread like `PLACED`: the tests run in one process, and only the
    /// leader's own pins are counted.
    #[cfg(test)]
    static LEADER_PINS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// The calling thread, the leader of a placed root scope, pinned to `S[0]`.
///
/// Dropping it gives the thread `S` back, on the normal path and on unwind.
/// Nested scopes on one thread stack: the previous placement is put back, unless
/// its [`Team`](crate::Team) was released meanwhile. That release could not give
/// the thread the team's set, because this pin stood on top; so this drop does.
pub(crate) struct LeaderPin {
    wide: CpuMask,
    owner: Owner,
    prev: Option<Placed>,
}

impl LeaderPin {
    /// Pins the calling thread onto `home = S[0]`, remembering `wide = S`.
    /// `None` when the kernel refuses the pin: the thread keeps `S`, the scope
    /// places its members anyway and nothing is restored at exit.
    pub(crate) fn enter(wide: &CpuMask, home: usize) -> Option<LeaderPin> {
        let prev = PLACED.with(|p| p.get());
        let owner = next_owner();
        if !place(wide, home, owner, false) {
            return None;
        }
        Some(LeaderPin {
            wide: *wide,
            owner,
            prev,
        })
    }

    /// The owner this pin is recorded under.
    pub(crate) fn owner(&self) -> Owner {
        self.owner
    }
}

/// Narrows the calling thread onto `home` and records the placement `wide` under
/// `owner`, a [`Team`](crate::Team) or not (`of_team`). `false` when the kernel
/// refuses the pin: the thread keeps the mask it had and nothing is recorded.
fn place(wide: &CpuMask, home: usize, owner: Owner, of_team: bool) -> bool {
    if !set_here_to(home) {
        return false;
    }
    #[cfg(test)]
    LEADER_PINS.with(|n| n.set(n.get() + 1));
    PLACED.with(|p| {
        p.set(Some(Placed {
            wide: *wide,
            home,
            owner,
            of_team,
        }))
    });
    true
}

/// Whether the calling thread leads a team already: a live [`Team`](crate::Team)
/// with workers that it created ([`Leads::claim`]), or a root scope that placed
/// it. A `Team` outlives the scope it is made in, so neither may be replaced by a
/// second `Team`.
pub(crate) fn leads_here() -> bool {
    LEADS.with(core::cell::Cell::get) != NO_OWNER || PLACED.with(|p| p.get()).is_some()
}

/// What a live [`Team`](crate::Team) holds of the thread that created it: the
/// mark that the thread leads a team and, once [`bind`](Leads::bind) succeeded,
/// the leader's pin on `S[0]`.
///
/// Dropping it (the `Team` is released, also on unwind) gives the thread the set
/// `S` it had before the `Team` was made. The `Team` is `!Send`, so that happens
/// on the thread that was bound.
pub(crate) struct Leads {
    owner: Owner,
    /// This value set the thread's mark (`false` for a team of one).
    marked: bool,
    /// The record is in this thread's `PLACED`.
    _thread_bound: core::marker::PhantomData<*const ()>,
}

impl Leads {
    /// Marks the calling thread as the leader of a team; `None` when it leads one
    /// already ([`leads_here`]).
    pub(crate) fn claim() -> Option<Leads> {
        if leads_here() {
            return None;
        }
        let owner = next_owner();
        LEADS.with(|l| l.set(owner));
        Some(Leads {
            owner,
            marked: true,
            _thread_bound: core::marker::PhantomData,
        })
    }

    /// The leader of a team of one: it has no worker and is pinned nowhere, so it
    /// neither marks the thread nor minds that the thread leads another team.
    pub(crate) fn alone() -> Leads {
        Leads {
            owner: NO_OWNER,
            marked: false,
            _thread_bound: core::marker::PhantomData,
        }
    }

    /// The owner this team's leader pin is recorded under.
    pub(crate) fn owner(&self) -> Owner {
        self.owner
    }

    /// Pins the calling thread onto `home = S[0]` until this value drops and
    /// reads the mask back. `false` when the kernel refused, or reports another
    /// mask: the thread then has `wide` again.
    pub(crate) fn bind(&self, wide: &CpuMask, home: usize) -> bool {
        if !place(wide, home, self.owner, true) {
            return false;
        }
        if is_here(home) {
            return true;
        }
        self.unbind();
        false
    }

    /// Gives the calling thread its set `S` back. Nothing happens when it is not
    /// bound, nor when a scope's pin stands on top of this one: the end of that
    /// scope then gives `S` back ([`LeaderPin`]).
    pub(crate) fn unbind(&self) {
        if !self.marked {
            return;
        }
        let Some(placed) = PLACED.with(|p| p.get()) else {
            return;
        };
        if placed.owner != self.owner {
            return;
        }
        // Best effort: a refused restore (a cpuset that shrank) leaves the thread
        // on `S[0]`, the mask it already had.
        let _ = set_here(&placed.wide);
        PLACED.with(|p| p.set(None));
    }
}

impl Drop for Leads {
    fn drop(&mut self) {
        self.unbind();
        if self.marked {
            LEADS.with(|l| l.set(NO_OWNER));
        }
    }
}

#[cfg(test)]
std::thread_local! {
    static AFFINITY_WRITES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// How many times the calling thread has set its affinity through this crate
/// (tests). Every thread counts its own, so tests that run at once do not mix.
#[cfg(all(test, feature = "parallel", target_os = "linux"))]
pub(crate) fn affinity_writes() -> usize {
    AFFINITY_WRITES.with(core::cell::Cell::get)
}

/// The panic of a member that cannot return to its CPU ([`SavedMask::resume`]).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) const REBIND_REFUSED: &str =
    "threadteam: a team member that was lent to other work could not be pinned on its CPU again";

/// Whether the calling thread's mask is exactly `{cpu}`: the check that a pin
/// took effect.
pub(crate) fn is_here(cpu: usize) -> bool {
    read_here().is_some_and(|mask| count(&mask) == 1 && contains(&mask, cpu))
}

/// How many leader pins the calling thread has taken so far: one per placement
/// it narrowed itself for (`LeaderPin::enter`, `place`), so a test can tell a
/// placement that is still held from one re-taken at every section. Test-only;
/// the counter is a thread-local `Cell` and nothing on a scope's path reads it.
#[cfg(test)]
#[cfg_attr(
    not(all(feature = "parallel", target_os = "linux")),
    allow(dead_code) // only the placement test (`parallel`, Linux) counts
)]
pub(crate) fn leader_pins() -> usize {
    LEADER_PINS.with(core::cell::Cell::get)
}

impl Drop for LeaderPin {
    fn drop(&mut self) {
        let (wide, prev) = match self.prev {
            Some(ended) if ended.has_ended() => (ended.wide, None),
            prev => (self.wide, prev),
        };
        // Best effort: a refused restore (a cpuset that shrank) leaves the
        // thread on `S[0]`, the mask it already had.
        let _ = set_here(&wide);
        PLACED.with(|p| p.set(prev));
    }
}

/// The leader's CPU in a [`Team`](crate::Team)'s placement plus one, which no
/// member takes; `0` when the team is not placed.
pub(crate) type Home = usize;

/// The [`Home`] of a placement: participant 0's CPU (`S[0]`) plus one.
pub(crate) fn home_of(placement: &Placement) -> Home {
    placement.get(0).map_or(0, |cpu| cpu + 1)
}

/// Checks that the leader of a team token is on `home` before an outermost
/// section the token dispatches (`fork`, `for_ranges`, `broadcast`) and before a
/// scope it opens (`team`).
///
/// On the thread the [`Team`](crate::Team) bound this is one read of the mask
/// and no write: the pin belongs to the team ([`Leads`]). The mask is read, not
/// assumed, because other code may have widened the thread meanwhile; then the
/// pin is put back, once, and stays. (A leader left on a member's CPU costs
/// milliseconds per section.)
///
/// On any other thread (a token moved to another thread, a token over a plain
/// reservation) nothing holds a pin for the token, so the thread is pinned for
/// this section or scope alone: `Some` is the guard, which gives the mask back.
///
/// Nothing changes when the team placed nothing (`home` is `0`), when the mask is
/// one CPU (the bound leader, or a pinned member whose CPU it must keep), when
/// the mask does not hold `home` (a caller that narrowed itself away from it: a
/// leader is never moved outside the mask its caller gave it), when the mask has
/// left the placement this thread already has (see below), or when the kernel
/// refuses.
///
/// A thread this crate placed is *not* a reason to decline by itself. A placed
/// leader runs on `{S[0]}`; [`widened`] puts `S` back for the duration of one
/// `TeamExec::external` call, and a team scope entered inside that call must be
/// able to place this thread again, on its own home (threadteam-rs#54). The
/// placement that decides this is the one recorded when the thread was placed:
/// narrowing into the nested team's home is allowed while the current mask still
/// belongs to it (`here ⊆ placed.wide`). A mask that reaches outside that
/// placement is a widening of the caller's own doing, and placing the thread
/// there would move it out of the set its caller gave it, so it is refused.
pub(crate) fn home_pin(home: Home, owner: Owner) -> Option<LeaderPin> {
    let home = home.checked_sub(1)?;
    let here = read_here()?;
    if count(&here) == 1 || !contains(&here, home) {
        return None;
    }
    if let Some(placed) = PLACED.with(|p| p.get()) {
        if owner != NO_OWNER && placed.owner == owner {
            // The team's own leader, widened behind the team's back.
            let _ = set_here_to(home);
            return None;
        }
        if !subset(&here, &placed.wide) {
            return None;
        }
    }
    LeaderPin::enter(&here, home)
}

/// Pins the calling thread onto `home` for one inline region of a single
/// participant of a plain token (the width-1 case of `PoolBuilder::cpus`; a
/// `Team`'s tokens never come here), and gives it the mask
/// it had when the guard drops, on return and on unwind. The previous mask is a
/// stack `CpuMask`: nothing allocates.
///
/// Nothing changes when the mask is one CPU already (the caller is pinned, or an
/// enclosing region put it there) or does not hold `home` (a leader is never
/// moved outside the mask its caller gave it), or when the kernel refuses.
pub(crate) fn inline_pin(home: usize) -> Option<LeaderPin> {
    let here = read_here()?;
    if count(&here) == 1 || !contains(&here, home) {
        return None;
    }
    LeaderPin::enter(&here, home)
}

/// Runs `f` with the calling thread's mask widened to `S` when its placement is
/// the one of `owner`, and puts `{S[0]}` back when `f` returns or unwinds. On any
/// other thread, in a scope that placed nobody, and in a scope that is not the one
/// this thread is placed for, it just calls `f`: that placement is not the
/// caller's to change. When that leaves `f` on the one CPU of a
/// [`Team`](crate::Team)'s leader, a debug build panics before `f`
/// ([`confined_by_a_team`]).
///
/// `{S[0]}` is put back only while the same placement is still in force. `f` can
/// end it (it drops the [`Team`](crate::Team)): the thread then has the mask that
/// end gave it, and narrowing it again would leave a pin that nobody owns.
///
/// Two `sched_setaffinity` calls per call, paid every time: nothing caches
/// "already wide" and nothing else skips the restore. A refused widening leaves
/// the thread as it was (on `{S[0]}`) and `f` still runs, then no restore is
/// needed; a refused restore leaves the thread wide until the placement ends and
/// its owner gives `S` back.
#[track_caller]
pub(crate) fn widened<R>(owner: Owner, f: impl FnOnce() -> R) -> R {
    struct Restore(Placed);
    impl Drop for Restore {
        fn drop(&mut self) {
            if placement_of(self.0.owner).is_some() {
                let _ = set_here_to(self.0.home);
            }
        }
    }
    debug_assert!(!confined_by_a_team(owner), "{NOT_THE_OWNER}");
    // `then`, not `then_some`: a refused widening must not even construct the
    // guard, whose `Drop` would issue the restore this path promises not to make.
    let _restore = placement_of(owner).and_then(|p| set_here(&p.wide).then(|| Restore(p)));
    f()
}

/// The debug assertion of [`widened`].
const NOT_THE_OWNER: &str = "threadteam: TeamExec::external on a scope that does not own the \
     calling thread's placement does not widen it, so the vendor call would run on one CPU; call \
     it on a scope of the placed Team's own token (TeamExec::widenable tells)";

/// Whether the calling thread is on one CPU because of the placement of a
/// [`Team`](crate::Team) that is not `owner`, so that [`widened`] would run its
/// call there. `false` on a thread nobody placed, and on a placed one that is wide
/// at the moment (inside the [`widened`] of the placement's own scope): a call from
/// there is not confined.
///
/// `false` too under the pin of one scope or region ([`LeaderPin`]). An inline
/// region of one participant ([`inline_pin`]), unless `Exec::team` opened it, has no
/// scope that owns its pin, so its caller could not do what the assertion asks for.
///
/// Reads the mask only when the placement is another team's. Debug builds only.
fn confined_by_a_team(owner: Owner) -> bool {
    PLACED
        .with(|p| p.get())
        .is_some_and(|placed| placed.of_team && placed.owner != owner)
        && read_here().is_some_and(|here| count(&here) == 1)
}

/// Whether [`widened`] would widen the calling thread for `owner`: the thread's
/// placement is `owner`'s. One thread-local read.
pub(crate) fn widens(owner: Owner) -> bool {
    placement_of(owner).is_some()
}

/// The calling thread's placement, if it is the one of `owner`.
fn placement_of(owner: Owner) -> Option<Placed> {
    PLACED.with(|p| p.get()).filter(|p| p.owner == owner)
}

/// Runs `f`, which starts threads of this crate, with the set `S` the calling
/// thread leads in: a thread inherits the mask of the thread that starts it, and a
/// pool built by the leader of a [`Team`](crate::Team) must not be confined to the
/// leader's CPU (nor leave such workers in the process-wide cache). A plain call
/// on a thread that is not placed or is wide already (inside [`widened`]).
pub(crate) fn on_callers_set<R>(f: impl FnOnce() -> R) -> R {
    match PLACED.with(|p| p.get()) {
        Some(placed) if read_here().is_some_and(|here| count(&here) == 1) => {
            widened(placed.owner, f)
        }
        _ => f(),
    }
}

/// What a member keeps of its placement: the mask it had before the reservation
/// pinned it, the CPU it is placed on, and whether it is away from that CPU.
///
/// The three are separate on purpose (threadteam-rs#154). The mask is saved once,
/// by the first [`pin`](Self::pin), and only [`restore`](Self::restore) gives it
/// up, so nothing that happens while the member is lent (foreign code may set the
/// thread's affinity) can replace it.
///
/// Written and read only by the thread that owns the slot: a slot id `i` is
/// only ever entered by the worker with index `i` (`claim_job` uses
/// `rayon::current_thread_index()`), and only that thread touches this value —
/// from its `member_loop` and the sections it runs, and from
/// `Awake::lend_member` when the same thread is about to run work that is not
/// its team's (`Exec::external`). Other threads read at most the flags
/// [`is_refused`](Self::is_refused) and [`owes_mask`](Self::owes_mask), which is why
/// one saved mask per slot and no cross-reservation cache is enough.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) struct SavedMask {
    mask: core::cell::UnsafeCell<core::mem::MaybeUninit<CpuMask>>,
    /// `mask` holds the member's own mask, which it is still owed.
    saved: AtomicBool,
    /// The CPU the reservation placed this member on plus one, `0` for none.
    cpu: AtomicUsize,
    /// The member has a CPU and is not known to be on it: it is lent, or its
    /// return was refused. It runs no team work until [`resume`](Self::resume)
    /// succeeds.
    away: AtomicBool,
    /// The last [`restore`](Self::restore) was refused: the thread has a mask that
    /// is not its own and no place. The one field the leader reads, after a join.
    refused: AtomicBool,
    /// The member could not return to its CPU in the middle of a share, which may
    /// have gone on since (it can catch the panic that reports this).
    strayed: AtomicBool,
}

// SAFETY: the `UnsafeCell` is only reached through `pin`, `lend` and `restore`,
// and all are called exclusively from threads that own the slot: a
// pool worker with index `i` is one fixed thread, it runs the member loop (and
// the sections) of slot `i` only, and `Awake::lend_member(i)`
// (`sched::unpin_worker`) is called on that same worker. The state those calls
// leave behind is restored before the loop
// returns the thread to Rayon, so no other thread observes it. All other fields
// are atomics, so a read from elsewhere is sound.
unsafe impl Sync for SavedMask {}

#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
impl SavedMask {
    pub(crate) const fn new() -> Self {
        SavedMask {
            mask: core::cell::UnsafeCell::new(core::mem::MaybeUninit::uninit()),
            saved: AtomicBool::new(false),
            cpu: AtomicUsize::new(0),
            away: AtomicBool::new(false),
            refused: AtomicBool::new(false),
            strayed: AtomicBool::new(false),
        }
    }

    /// Places the calling thread, this slot's member, on `cpu` and reads the mask
    /// back. The mask it had is saved first unless one is saved already, so
    /// [`restore`](Self::restore) gives back what it had before the reservation.
    /// `false` when the kernel refuses or reports another mask: the member then
    /// has no place, and keeps the saved mask for `restore`.
    pub(crate) fn pin(&self, cpu: usize) -> bool {
        if !self.saved.load(Ordering::Relaxed) {
            // `read_here` is `None` off Linux and when the kernel refuses a mask
            // larger than `cpu_set_t`: then nothing is changed.
            let Some(mask) = read_here() else {
                return false;
            };
            // SAFETY: this thread owns the cell (see the `Sync` note).
            unsafe { (*self.mask.get()).write(mask) };
            self.saved.store(true, Ordering::Relaxed);
        }
        let placed = set_here_to(cpu) && is_here(cpu);
        self.cpu
            .store(if placed { cpu + 1 } else { 0 }, Ordering::Relaxed);
        self.away.store(false, Ordering::Relaxed);
        placed
    }

    /// Gives the calling thread its saved mask for work that is not its team's.
    /// `true` when it was on its CPU: [`resume`](Self::resume) has to follow,
    /// whatever that work does to the thread's mask and also when the kernel
    /// refuses the saved mask (a cpuset changed under us), which leaves the
    /// thread where it is.
    pub(crate) fn lend(&self) -> bool {
        // A share that strayed and calls out again is owed another try to return.
        if self.cpu.load(Ordering::Relaxed) == 0 || (self.is_away() && !self.has_strayed()) {
            return false;
        }
        // SAFETY: a member with a CPU was pinned, which wrote the mask, on this
        // thread (see `Sync`).
        let _ = set_here(unsafe { (*self.mask.get()).assume_init_ref() });
        self.away.store(true, Ordering::Relaxed);
        true
    }

    /// Whether the member has a CPU and is not known to be on it.
    #[inline]
    pub(crate) fn is_away(&self) -> bool {
        self.away.load(Ordering::Relaxed)
    }

    /// Puts a member that is away back on its CPU, before it runs team work
    /// again. `false` when that failed: the member is still away.
    pub(crate) fn resume(&self) -> bool {
        if !self.is_away() {
            return true;
        }
        let Some(cpu) = self.cpu.load(Ordering::Relaxed).checked_sub(1) else {
            return true;
        };
        let back = is_here(cpu) || (set_here_to(cpu) && is_here(cpu));
        self.away.store(!back, Ordering::Relaxed);
        back
    }

    /// Gives the calling thread the mask it had before the reservation, whatever
    /// mask it has now, and forgets its place: the reservation ends, or its
    /// placement does. Nothing happens when nothing is saved.
    ///
    /// `false` when the kernel refuses the saved mask: it is kept for a later
    /// attempt, and until one succeeds ([`is_refused`](Self::is_refused)) the thread
    /// has a mask that is not its own and must run nothing.
    #[must_use]
    pub(crate) fn restore(&self) -> bool {
        self.restore_by(set_here)
    }

    /// [`restore`](Self::restore) through `set`, which a test makes refuse.
    fn restore_by(&self, set: impl FnOnce(&CpuMask) -> bool) -> bool {
        if !self.saved.load(Ordering::Relaxed) {
            return true;
        }
        // SAFETY: written by `pin` on this thread (see `Sync`).
        let back = set(unsafe { (*self.mask.get()).assume_init_ref() });
        self.saved.store(!back, Ordering::Relaxed);
        self.refused.store(!back, Ordering::Relaxed);
        self.cpu.store(0, Ordering::Relaxed);
        self.away.store(false, Ordering::Relaxed);
        back
    }

    /// A restore that the kernel refuses (tests).
    #[cfg(test)]
    pub(crate) fn restore_refused(&self) -> bool {
        self.restore_by(|_| false)
    }

    /// Whether the last restore was refused. The leader may ask after a join with
    /// the member, which orders the member's store before the read.
    #[inline]
    pub(crate) fn is_refused(&self) -> bool {
        self.refused.load(Ordering::Relaxed)
    }

    /// Notes that the member is off its CPU inside a share.
    pub(crate) fn stray(&self) {
        self.strayed.store(true, Ordering::Relaxed);
    }

    /// Whether the member was off its CPU inside the share it runs.
    #[inline]
    pub(crate) fn has_strayed(&self) -> bool {
        self.strayed.load(Ordering::Relaxed)
    }

    /// [`has_strayed`](Self::has_strayed) at the end of the share, which ends it.
    #[inline]
    pub(crate) fn take_strayed(&self) -> bool {
        let strayed = self.has_strayed();
        if strayed {
            self.strayed.store(false, Ordering::Relaxed);
        }
        strayed
    }

    /// Whether a mask is saved, which the member is owed: it is pinned, or its
    /// restore was refused, or it has not come to it yet.
    pub(crate) fn owes_mask(&self) -> bool {
        self.saved.load(Ordering::Relaxed)
    }

    /// The CPU of its placement plus one, `0` for none (tests).
    #[cfg(test)]
    pub(crate) fn place(&self) -> usize {
        self.cpu.load(Ordering::Relaxed)
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use core::mem;

    /// The most CPUs a `cpu_set_t` can hold: its representable bits (1024 on
    /// Linux, 128 bytes).
    const SETSIZE: usize = 8 * mem::size_of::<libc::cpu_set_t>();

    /// A thread's CPU set, on the stack (`cpu_set_t`, 128 bytes).
    #[derive(Clone, Copy)]
    pub(crate) struct CpuMask {
        set: libc::cpu_set_t,
    }

    /// A mask holding exactly `cpus`. Tests only: production masks come from
    /// the kernel ([`read_here`]).
    #[cfg(test)]
    pub(crate) fn mask_from(cpus: &[u16]) -> CpuMask {
        // SAFETY: a zeroed `cpu_set_t`; `CPU_ZERO`/`CPU_SET` only clear and set
        // bits, and every caller keeps the indices inside the set.
        unsafe {
            let mut set = mem::zeroed::<libc::cpu_set_t>();
            libc::CPU_ZERO(&mut set);
            for &cpu in cpus {
                libc::CPU_SET(usize::from(cpu), &mut set);
            }
            CpuMask { set }
        }
    }

    /// The calling thread's affinity mask, or `None` when the syscall refuses
    /// it (a kernel mask larger than `cpu_set_t`, no current thread).
    pub(crate) fn read_here() -> Option<CpuMask> {
        // SAFETY: a `cpu_set_t` is plain data; the call writes at most its size.
        let mut set = unsafe { mem::zeroed::<libc::cpu_set_t>() };
        // SAFETY: `set` is a valid, correctly sized `cpu_set_t`; pid 0 is the
        // calling thread, so this thread is the one that is read.
        let r = unsafe { libc::sched_getaffinity(0, mem::size_of::<libc::cpu_set_t>(), &mut set) };
        (r == 0).then_some(CpuMask { set })
    }

    /// Sets the calling thread's mask. `false` when the kernel refuses it; the
    /// thread keeps the mask it had.
    pub(crate) fn set_here(mask: &CpuMask) -> bool {
        #[cfg(test)]
        super::AFFINITY_WRITES.with(|n| n.set(n.get() + 1));
        // SAFETY: reads a valid `cpu_set_t` of the right size for pid 0 (the
        // calling thread): the calling thread is the one being moved.
        let r = unsafe { libc::sched_setaffinity(0, mem::size_of::<libc::cpu_set_t>(), &mask.set) };
        r == 0
    }

    /// Pins the calling thread onto exactly `cpu`.
    pub(crate) fn set_here_to(cpu: usize) -> bool {
        if cpu >= SETSIZE {
            return false;
        }
        // SAFETY: a zeroed `cpu_set_t`; `CPU_ZERO`/`CPU_SET` only clear and set
        // bits, and `cpu < SETSIZE` keeps the index inside the set.
        unsafe {
            let mut set = mem::zeroed::<libc::cpu_set_t>();
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(cpu, &mut set);
            set_here(&CpuMask { set })
        }
    }

    /// Whether `cpu` is in the set.
    pub(crate) fn contains(mask: &CpuMask, cpu: usize) -> bool {
        if cpu >= SETSIZE {
            return false;
        }
        // SAFETY: reads one bit of a valid set.
        unsafe { libc::CPU_ISSET(cpu, &mask.set) }
    }

    /// Whether every CPU of `a` is also in `b`.
    pub(crate) fn subset(a: &CpuMask, b: &CpuMask) -> bool {
        (0..SETSIZE).all(|cpu| {
            // SAFETY: reads one bit of each valid set.
            !unsafe { libc::CPU_ISSET(cpu, &a.set) } || unsafe { libc::CPU_ISSET(cpu, &b.set) }
        })
    }

    /// Number of CPUs in the set.
    pub(crate) fn count(mask: &CpuMask) -> usize {
        // SAFETY: only counts the bits of a valid set.
        let n = unsafe { libc::CPU_COUNT(&mask.set) };
        n.max(0) as usize
    }

    /// Writes the CPUs of the set into `out` in ascending order; returns how
    /// many (at most `out.len()`).
    pub(crate) fn cpus(mask: &CpuMask, out: &mut [u16]) -> usize {
        let mut n = 0;
        for cpu in 0..SETSIZE.min(usize::from(u16::MAX)) {
            if n == out.len() {
                break;
            }
            // SAFETY: reads one bit of a valid set.
            if unsafe { libc::CPU_ISSET(cpu, &mask.set) } {
                out[n] = cpu as u16;
                n += 1;
            }
        }
        n
    }
}

#[cfg(not(target_os = "linux"))]
#[allow(dead_code)] // the option is accepted and does nothing off Linux
mod sys {
    /// No CPU set off Linux: every operation is a no-op.
    #[derive(Clone, Copy)]
    pub(crate) struct CpuMask(());

    pub(crate) fn read_here() -> Option<CpuMask> {
        None
    }

    pub(crate) fn set_here(_mask: &CpuMask) -> bool {
        false
    }

    pub(crate) fn set_here_to(_cpu: usize) -> bool {
        false
    }

    pub(crate) fn contains(_mask: &CpuMask, _cpu: usize) -> bool {
        false
    }

    pub(crate) fn subset(_a: &CpuMask, _b: &CpuMask) -> bool {
        false
    }

    pub(crate) fn count(_mask: &CpuMask) -> usize {
        0
    }

    pub(crate) fn cpus(_mask: &CpuMask, _out: &mut [u16]) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpulist::parse_cpulist;

    #[test]
    fn spans_nodes_counts_only_known_nodes() {
        assert!(!spans_nodes([]));
        assert!(!spans_nodes([0, 0, 0]));
        assert!(spans_nodes([0, 0, 1]));
        // The leader alone on another node.
        assert!(spans_nodes([1, 0, 0]));
        assert!(!spans_nodes([NO_NODE, NO_NODE]));
        assert!(!spans_nodes([NO_NODE, 2, NO_NODE, 2]));
        assert!(spans_nodes([NO_NODE, 2, NO_NODE, 3]));
    }

    fn plan_on(
        nodes: Vec<(usize, Vec<usize>)>,
        places: crate::Places,
    ) -> crate::domain_map::Placer {
        let topology = crate::Topology::from_sets(None, Some(nodes), None, None).unwrap();
        crate::domain_map::Placer::new(
            topology,
            &[places],
            &[crate::ProcBind::Close],
            crate::DomainLevel::NumaDomain,
        )
    }

    fn plan(places: crate::Places) -> crate::domain_map::Placer {
        plan_on(vec![(0, vec![0, 1, 2, 3]), (1, vec![4, 5, 6, 7])], places)
    }

    fn pinned(r: &crate::domain_map::Resolved) -> Vec<usize> {
        match r.pin() {
            crate::domain_map::Pin::Cpus(c) => c.iter().map(|&c| usize::from(c)).collect(),
            other => panic!("expected a placement, got {other:?}"),
        }
    }

    fn order_of(plan: &crate::domain_map::Placer, bind: crate::ProcBind, n: usize) -> Vec<usize> {
        let mask: Vec<usize> = (0..8).collect();
        pinned(&plan.root_on(&mask, bind, n))
    }

    /// `Primary` places like `Close` from the leader's place (the documented
    /// divergence): one CPU per member, never T participants on one place.
    /// The map reports what is pinned.
    #[test]
    fn primary_gives_the_cpu_order_and_the_map_of_close() {
        use crate::ProcBind::{Close, Primary};
        let plan = plan(crate::Places::Threads);
        assert_eq!(order_of(&plan, Primary, 4), order_of(&plan, Close, 4));
        assert_eq!(order_of(&plan, Primary, 4), [0, 1, 2, 3]);
        let mask: Vec<usize> = (0..8).collect();
        let primary = plan.root_on(&mask, Primary, 6);
        let close = plan.root_on(&mask, Close, 6);
        assert_eq!(primary.places(), close.places());
        // Six members on one-CPU places span both nodes, and the map says so.
        assert_eq!(primary.domains().len(), 2);
    }

    /// An explicit `Places::List` decides the order, not the host topology.
    #[test]
    fn an_explicit_place_list_decides_the_cpu_order() {
        let list = crate::Places::List(vec![vec![0], vec![2], vec![1], vec![3]]);
        let plan = plan(list);
        assert_eq!(order_of(&plan, crate::ProcBind::Close, 4), [0, 2, 1, 3]);
    }

    /// A coarse place is filled in ascending CPU order, one participant per
    /// CPU (#88 §4): `NumaDomains` on two nodes of 48 CPUs with `T = 96`
    /// gives every CPU one participant, the first 48 on the leader's node.
    #[test]
    fn coarse_places_give_one_cpu_per_participant() {
        use crate::ProcBind::{Close, Spread};
        let nodes = vec![(0, (0..48).collect()), (1, (48..96).collect())];
        let plan = plan_on(nodes, crate::Places::NumaDomains);
        let mask: Vec<usize> = (0..96).collect();
        for bind in [Close, Spread] {
            let r = plan.root_on(&mask, bind, 96);
            assert_eq!(pinned(&r), (0..96).collect::<Vec<_>>(), "{bind:?}");
            assert_eq!(r.domains().len(), 2);
            assert!(r.places().iter().all(|p| p.domain_width == 48));
            // T > P: four participants on two nodes, two consecutive ones each.
            assert_eq!(pinned(&plan.root_on(&mask, bind, 4)), [0, 1, 48, 49]);
            // One participant more than a place holds: nothing is pinned and
            // the map is unknown.
            let over = plan.root_on(&mask, bind, 97);
            assert_eq!(over.pin(), &crate::domain_map::Pin::TooFew);
            assert_eq!(over.domains(), &[crate::DomainKey::UNKNOWN]);
        }
    }

    /// The map is resolved over the leader's actual mask: a mask that is the
    /// second node only (positions are not OS ids) places, and reports, the
    /// participants on that node, not on the machine's first CPUs.
    #[test]
    fn the_map_follows_the_leaders_mask() {
        let plan = plan(crate::Places::Threads);
        let second: Vec<usize> = (4..8).collect();
        let first: Vec<usize> = (0..4).collect();
        let on_second = plan.root_on(&second, crate::ProcBind::Close, 4);
        let on_first = plan.root_on(&first, crate::ProcBind::Close, 4);
        assert_eq!(pinned(&on_second), [4, 5, 6, 7]);
        assert_eq!(on_second.domains().len(), 1);
        assert_eq!(on_first.domains().len(), 1);
        assert_ne!(on_second.domains(), on_first.domains());
        assert_ne!(on_second.places()[0].node, on_first.places()[0].node);
        // A mask smaller than the region pins nobody, and the map is unknown.
        let small = plan.root_on(&second, crate::ProcBind::Close, 5);
        assert_eq!(small.pin(), &crate::domain_map::Pin::TooFew);
        assert!(small.places().iter().all(|p| p.domain.is_unknown()));
    }

    #[test]
    fn sysfs_cpu_lists_parse() {
        assert_eq!(parse_cpulist("0-3,8,10-11\n"), [0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpulist(""), Vec::<usize>::new());
        assert_eq!(parse_cpulist("5"), [5]);
        assert_eq!(
            parse_cpulist("x,2,3-1"),
            [2],
            "malformed pieces are skipped"
        );
    }

    /// The refusal assertion in `tests/pinning.rs` sees the mask, and a placement
    /// onto the CPU the thread is already on leaves the mask unchanged. What
    /// separates "refused" from "placed again on the same CPU" is the recorded
    /// placement `S`, which `available()` reports: a second placement would
    /// replace `S` with the one-CPU mask the thread runs on and halve the answer.
    #[test]
    fn a_refused_second_placement_keeps_the_recorded_set() {
        let Some(wide) = read_here() else {
            return; // not Linux, or no affinity support: nothing to place
        };
        let width = count(&wide);
        if width < 2 {
            return; // one allowed CPU: the placement is skipped by design
        }
        let mut first_cpu = [0u16; 1];
        assert_eq!(cpus(&wide, &mut first_cpu), 1, "a CPU in a non-empty mask");
        let home = usize::from(first_cpu[0]);
        // A refused pin is supported behaviour (`LeaderPin::enter` returns `None`
        // and the scope places nobody), so this is a skip, not a failure.
        let Some(first) = LeaderPin::enter(&wide, home) else {
            eprintln!("skipped: the kernel refused to pin this thread");
            return;
        };
        assert_eq!(
            available(),
            width,
            "the recorded set is the one the scope started in"
        );

        assert!(
            home_pin(home + 1, next_owner()).is_none(),
            "a second placement in the same scope is refused"
        );
        assert_eq!(
            available(),
            width,
            "the refused placement must not overwrite the recorded set"
        );

        drop(first);
        assert_eq!(
            available(),
            width,
            "the set comes back when the placement ends"
        );
    }

    /// The team binding of a thread: one at a time, `S` stays the set the thread
    /// leads in, a leader that other code widened is put back for good, and the
    /// drop restores `S` (threadteam-rs#154).
    #[test]
    fn a_thread_is_bound_once_and_gets_its_set_back() {
        let Some(wide) = read_here() else {
            return; // not Linux, or no affinity support: nothing to place
        };
        if count(&wide) < 2 {
            return; // one allowed CPU: the placement is skipped by design
        }
        let mut first_cpu = [0u16; 1];
        assert_eq!(cpus(&wide, &mut first_cpu), 1, "a CPU in a non-empty mask");
        let home = usize::from(first_cpu[0]);
        assert!(!leads_here());
        let leads = Leads::claim().expect("a free thread");
        assert!(Leads::claim().is_none(), "one team at a time, also unbound");
        if !leads.bind(&wide, home) {
            eprintln!("skipped: the kernel refused to pin this thread");
            return;
        }
        assert!(is_here(home));
        assert_eq!(available(), count(&wide), "it leads |S| CPUs");
        assert!(home_pin(home + 1, leads.owner()).is_none());
        // Other code widens the thread: the next entry puts the pin back and
        // hands out no guard that would undo it.
        assert!(set_here(&wide));
        assert!(home_pin(home + 1, leads.owner()).is_none());
        assert!(is_here(home), "back home, and staying there");
        drop(leads);
        assert_eq!(read_here().map(|m| count(&m)), Some(count(&wide)));
        assert!(!leads_here(), "the thread may lead another team");
    }

    /// [`widened`] changes only the placement it is asked for, and puts nothing
    /// back once that placement has ended, also on unwind.
    #[cfg(target_os = "linux")]
    #[test]
    fn widened_restores_only_the_placement_it_widened() {
        let Some(wide) = read_here() else {
            return; // not Linux, or no affinity support: nothing to place
        };
        if count(&wide) < 2 {
            return; // one allowed CPU: the placement is skipped by design
        }
        let mut first_cpu = [0u16; 1];
        assert_eq!(cpus(&wide, &mut first_cpu), 1, "a CPU in a non-empty mask");
        let home = usize::from(first_cpu[0]);
        let width = || read_here().map(|m| count(&m));
        for unwinds in [false, true] {
            let leads = Leads::claim().expect("a free thread");
            if !leads.bind(&wide, home) {
                eprintln!("skipped: the kernel refused to pin this thread");
                return;
            }
            let owner = leads.owner();
            // Two CPUs, so that the thread is not confined (no debug assertion)
            // and a widening to `S` would show where `S` has more.
            let mut two = [0u16; 2];
            assert_eq!(cpus(&wide, &mut two), 2);
            for other in [NO_OWNER, next_owner()] {
                assert!(set_here(&sys::mask_from(&two)));
                widened(other, || {
                    assert_eq!(width(), Some(2), "another's placement")
                });
                assert_eq!(width(), Some(2), "nor narrowed after the call");
            }
            assert!(set_here_to(home));
            widened(owner, || assert_eq!(width(), Some(count(&wide))));
            assert!(is_here(home), "narrowed again while the placement lives");
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                widened(owner, move || {
                    drop(leads);
                    assert!(!unwinds, "boom");
                })
            }));
            assert_eq!(r.is_err(), unwinds);
            assert_eq!(
                width(),
                Some(count(&wide)),
                "the released thread stays wide"
            );
            assert!(!leads_here());
        }
    }

    /// The debug assertion of [`widened`] trips exactly when the call would run on
    /// the one CPU of another team's leader; a release build makes the plain call.
    #[test]
    fn widened_asserts_only_where_another_team_confines_the_call() {
        let Some(wide) = read_here() else {
            return; // not Linux, or no affinity support: nothing to place
        };
        if count(&wide) < 2 {
            return; // one allowed CPU: the placement is skipped by design
        }
        // Nobody placed this thread: a plain call, whatever the scope.
        for owner in [NO_OWNER, next_owner()] {
            assert!(!confined_by_a_team(owner) && !widens(owner));
            assert_eq!(widened(owner, || 7), 7);
        }
        let mut first_cpu = [0u16; 1];
        assert_eq!(cpus(&wide, &mut first_cpu), 1, "a CPU in a non-empty mask");
        let home = usize::from(first_cpu[0]);
        // The pin of one scope or region, which no team holds: a plain call.
        let Some(pin) = LeaderPin::enter(&wide, home) else {
            eprintln!("skipped: the kernel refused to pin this thread");
            return;
        };
        for other in [NO_OWNER, next_owner()] {
            assert!(!confined_by_a_team(other) && !widens(other));
            assert!(widened(other, || is_here(home)), "called, on the one CPU");
        }
        assert!(widens(pin.owner()));
        drop(pin);

        let leads = Leads::claim().expect("a free thread");
        assert!(leads.bind(&wide, home), "the same pin was accepted above");
        let owner = leads.owner();
        for other in [NO_OWNER, next_owner()] {
            assert!(confined_by_a_team(other) && !widens(other));
            let mut ran = false;
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                widened(other, || ran = true)
            }));
            assert_eq!(r.is_err(), cfg!(debug_assertions));
            assert_eq!(ran, !cfg!(debug_assertions), "it panics before the call");
            if let Err(payload) = r {
                let text = payload.downcast_ref::<String>().map(String::as_str);
                assert_eq!(text, Some(NOT_THE_OWNER));
            }
            assert!(is_here(home), "the placement is untouched");
        }
        // The owning scope, and another one inside its call, where the thread is wide.
        assert!(!confined_by_a_team(owner) && widens(owner));
        widened(owner, || {
            assert!(!confined_by_a_team(NO_OWNER) && !widens(NO_OWNER));
            assert_eq!(
                widened(NO_OWNER, || read_here().map(|m| count(&m))),
                Some(count(&wide))
            );
        });
        drop(leads);
        assert!(
            !confined_by_a_team(NO_OWNER) && !widens(owner),
            "placement over"
        );
    }

    /// threadteam-rs#62: the CPU count is read once per thread, and a mask
    /// change this crate makes forgets it. A mask changed behind the memo is
    /// deliberately not observed until this crate moves the thread again.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_cpu_count_is_memoised_until_this_crate_moves_the_thread() {
        let whole = match read_here() {
            Some(mask) if count(&mask) >= 2 => mask,
            _ => {
                eprintln!("skipped: need at least 2 CPUs in the calling thread mask");
                return;
            }
        };
        let wide = count(&whole);
        assert_eq!(available(), wide, "the first read answers the mask");
        let mut first = [0u16; 1];
        assert_eq!(cpus(&whole, &mut first), 1, "the mask holds a CPU");
        let one = sys::mask_from(&first[..]);
        assert!(sys::set_here(&one), "restricting the calling thread");
        assert_eq!(
            available(),
            wide,
            "no kernel read on the next mint: the memo answers"
        );
        assert!(set_here(&one), "a mask change this crate makes");
        assert_eq!(available(), 1, "which forgets the memo");
        assert!(set_here(&whole), "restoring the calling thread mask");
        assert_eq!(available(), wide);
    }
}
