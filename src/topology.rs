//! The machine a pool places on, as CPU sets (threadteam-rs#88 §1).
//!
//! [`Topology`] is the only type of this crate shaped by OS CPU ids: it is the
//! boundary with sysfs. It lists, as sets of OS CPU ids, the sockets, the NUMA
//! domains (each with its node id and socket), the last-level-cache domains
//! (each with its node) and the cores of the machine. Nothing placement or team
//! APIs take is an OS CPU id; they work on positions in the calling thread's
//! affinity mask and on these sets.
//!
//! A level the host does not report collapses into the next coarser one, as
//! OpenMP implementations do: no NUMA nodes gives one domain per socket, no
//! last-level cache gives one cache domain per NUMA domain, no package id gives
//! one socket for the machine. Cores the host does not report are single CPUs
//! (each hardware thread its own core). Likewise, a host that reports no core
//! performance classes collapses to one class containing all CPUs, next to the
//! existing collapse of an unplaced region (including off Linux, where there is
//! no CPU affinity) to one [`DomainKey::UNKNOWN`](crate::DomainKey::UNKNOWN)
//! domain with [`PerfClass::UNKNOWN`](crate::PerfClass::UNKNOWN). Off Linux the
//! whole machine is one socket, one NUMA domain and one cache domain, while
//! macOS still populates [`Topology::perf_class_counts`] from
//! `hw.nperflevels` / `hw.perflevelN.logicalcpu`.

use crate::domain_map::{NodeKey, PerfClass};
use std::fmt;
use std::path::{Path, PathBuf};

/// A set of OS CPU ids, ascending, without duplicates.
type CpuSet = Box<[usize]>;

/// The local CPUID hybrid state observed while reading sysfs, so `detect`
/// knows whether its affinity-migrating leaf `0x1A` scan can run.
enum CpuidProbe {
    /// The sysfs path did not run the local CPUID check.
    NotProbed,
    /// CPUID is disabled or does not advertise a hybrid part: skip the scan.
    Skip,
    /// CPUID is enabled and advertises a hybrid part: scan for classes.
    Classify,
}

struct SysfsResult {
    topology: Topology,
    #[cfg_attr(
        not(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64"))),
        allow(dead_code)
    )]
    cpuid: CpuidProbe,
}

/// The largest OS CPU id this module reads, plus one. Larger ids in a sysfs
/// list are ignored, as `pin` does.
const MAX_CPUS: usize = 1024;

/// One CPU of the machine, named by its OS CPU id.
///
/// The only OS CPU id the public API takes or returns: the explicit set of
/// [`PoolBuilder::cpus`](crate::PoolBuilder::cpus) and the CPUs of
/// [`Topology::nodes`]. Placement itself works on positions in a CPU set, not
/// on ids.
///
/// # Examples
///
/// ```
/// let cpu = threadteam::CoreId::new(3);
/// assert_eq!(cpu.get(), 3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CoreId(usize);

impl CoreId {
    /// The CPU with OS id `id`.
    pub const fn new(id: usize) -> CoreId {
        CoreId(id)
    }

    /// The OS CPU id.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// A NUMA domain of a [`Topology`]: the CPUs of one node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NumaDomain {
    node: usize,
    socket: usize,
    cpus: CpuSet,
    /// The same CPUs in locality order: by cache domain, then by core, then
    /// ascending.
    ordered: Box<[CoreId]>,
}

impl NumaDomain {
    /// The OS node id (`N` of `/sys/devices/system/node/nodeN`). When the host
    /// reports no nodes, the domain is a socket and this is the index of its
    /// socket.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn node(&self) -> usize {
        self.node
    }

    /// The index of the socket that holds the lowest CPU of this domain, in
    /// the order of the sockets' lowest CPUs.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn socket(&self) -> usize {
        self.socket
    }

    /// The OS CPU ids of this domain, ascending.
    pub(crate) fn cpus(&self) -> &[usize] {
        &self.cpus
    }
}

/// A last-level-cache domain of a [`Topology`]: the CPUs that share one
/// last-level unified cache **and** one NUMA node (L3 ∩ node), so a cache
/// domain never spans nodes, also under sub-NUMA clustering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CacheDomain {
    node: usize,
    cpus: CpuSet,
}

impl CacheDomain {
    /// The node id ([`NumaDomain::node`]) of the NUMA domain this cache domain
    /// lies in.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn node(&self) -> usize {
        self.node
    }

    /// The OS CPU ids of this domain, ascending.
    pub(crate) fn cpus(&self) -> &[usize] {
        &self.cpus
    }
}

/// The detected machine as CPU sets: sockets, NUMA domains, last-level-cache
/// domains and cores.
///
/// Every level partitions the same set of CPUs, each
/// cache domain lies in one NUMA domain and each core in one cache domain. Sets
/// are listed in the order of their lowest CPU.
///
/// The CPU numbering is OS CPU ids, here only: this type is the sysfs boundary.
///
/// # Examples
///
/// ```
/// let topology = threadteam::Topology::detect();
/// assert!(topology.node_count() >= 1);
/// assert!(topology.domain_count() >= topology.node_count());
/// assert!(topology.socket_count() >= 1);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    cpus: CpuSet,
    sockets: Box<[CpuSet]>,
    numa: Box<[NumaDomain]>,
    caches: Box<[CacheDomain]>,
    cores: Box<[CpuSet]>,
    /// `(cpu, bytes)` of the last-level cache each CPU reaches, ascending by
    /// CPU. Empty unless the caller gave sizes.
    cache_bytes: Box<[(usize, usize)]>,
    /// `(cpu, bytes)` of the L2 cache each CPU reaches, ascending by CPU.
    /// Empty unless the caller or sysfs gave sizes.
    l2_bytes: Box<[(usize, usize)]>,
    /// CPUs of each performance class, fastest first, ascending by OS CPU id
    /// within each class. Empty when the host reports multiple classes as
    /// counts without OS CPU ids (macOS Apple Silicon).
    perf_classes: Box<[Box<[CoreId]>]>,
    /// Logical CPUs in each performance class, fastest first; never empty.
    perf_class_counts: Box<[usize]>,
}

/// Why a [`Topology`] could not be built ([`Topology::from_sysfs`],
/// [`Topology::from_cpu_sets`]) could not read a topology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopologyError {
    message: String,
}

impl TopologyError {
    fn new(message: impl Into<String>) -> Self {
        TopologyError {
            message: message.into(),
        }
    }
}

impl fmt::Display for TopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cannot read the CPU topology: {}", self.message)
    }
}

impl std::error::Error for TopologyError {}

impl Topology {
    /// The topology of the host.
    ///
    /// On Linux it reads `/sys/devices/system` ([`from_sysfs`](Self::from_sysfs))
    /// and probes core performance classes from `/sys/devices/cpu_core/cpus`
    /// and `/sys/devices/cpu_atom/cpus`, `cpu/cpu*/cpu_capacity`, and on
    /// hybrid x86 hosts CPUID leaf `0x1A` when sysfs does not distinguish
    /// classes (if the CPUID status query is unavailable, classification is
    /// skipped and cache sizes are read per CPU). On Apple targets it reads
    /// `hw.nperflevels` and
    /// `hw.perflevelN.logicalcpu` into [`perf_class_counts`](Self::perf_class_counts).
    /// When probing fails, or off Linux, the machine is one socket, one NUMA
    /// domain and one cache domain over CPUs `0..n`, `n` the available
    /// parallelism, each CPU its own core; a host that reports no performance
    /// classes collapses to one class, matching the one-[`DomainKey::UNKNOWN`](crate::DomainKey::UNKNOWN)
    /// domain collapse of an unplaced region.
    ///
    /// Reads files and allocates: call it once, at setup.
    pub fn detect() -> Topology {
        #[cfg(target_os = "linux")]
        if let Ok(result) = Topology::from_sysfs_impl(Path::new("/sys/devices/system"), true) {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            let mut topology = result.topology;
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            let topology = result.topology;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if topology.perf_class_counts.len() == 1 {
                let classes = match result.cpuid {
                    CpuidProbe::Skip => None,
                    CpuidProbe::Classify => probe_x86_cpuid_hybrid_classified(&topology.cpus),
                    CpuidProbe::NotProbed => probe_x86_cpuid_hybrid(&topology.cpus),
                };
                if let Some(classes) = classes {
                    topology.set_perf_classes(classes);
                }
            }
            return topology;
        }
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        #[cfg_attr(not(target_vendor = "apple"), allow(unused_mut))]
        let mut topology = Topology::single((0..n).collect());
        #[cfg(target_vendor = "apple")]
        if let Some(counts) = probe_apple_perf_levels() {
            if counts.len() >= 2 {
                topology.perf_classes = Box::default();
                topology.perf_class_counts = counts.into();
            }
        }
        topology
    }

    /// Reads a topology from a sysfs tree rooted at `root` (on Linux,
    /// `/sys/devices/system`):
    ///
    /// * `node/node*/cpulist`: the NUMA domains;
    /// * `cpu/cpu*/topology/physical_package_id`: the sockets;
    /// * `cpu/cpu*/topology/core_cpus_list`, else `thread_siblings_list`: the
    ///   cores; when `cpu/smt/active` is `0`, every CPU is its own core;
    /// * `cpu/cpu*/cache/index*/{level,type,shared_cpu_list}`: the last-level
    ///   cache, the highest `Unified` cache with a readable sharing list (its
    ///   size is the highest `Unified` cache with a parseable, positive size,
    ///   chosen independently).
    ///
    /// The CPUs are those with a `cpu/cpu*/topology` directory, else those the
    /// nodes list. A level whose files are missing collapses into the next
    /// coarser one: no NUMA nodes gives one domain per socket, no last-level
    /// cache one cache domain per NUMA domain, no package id one socket. No
    /// core data gives one core per CPU.
    ///
    /// # Errors
    ///
    /// When no CPU is found, or when the files of a level that is present do
    /// not partition the CPUs (a CPU in two nodes, a node naming a CPU that
    /// does not exist).
    pub fn from_sysfs(root: impl AsRef<Path>) -> Result<Topology, TopologyError> {
        Self::from_sysfs_impl(root.as_ref(), false)
            .map(|SysfsResult { topology, cpuid: _ }| topology)
    }

    fn from_sysfs_impl(root: &Path, host_root: bool) -> Result<SysfsResult, TopologyError> {
        let display_root = root;
        let resolved = std::fs::canonicalize(root).ok();
        let root = resolved.as_deref().unwrap_or(root);
        let pmu_root = if display_root.parent().is_some_and(|devices| {
            devices.join("cpu_core").is_dir() || devices.join("cpu_atom").is_dir()
        }) {
            display_root
        } else {
            root
        };
        let cpu_dirs = numbered(&root.join("cpu"), "cpu");
        let active: Vec<(usize, PathBuf)> = cpu_dirs
            .into_iter()
            .filter(|(_, dir)| dir.join("topology").is_dir())
            .collect();
        let active_cpus: Vec<usize> = active.iter().map(|(cpu, _)| *cpu).collect();

        let nodes: Vec<(usize, Vec<usize>)> = numbered(&root.join("node"), "node")
            .into_iter()
            .filter_map(|(id, dir)| {
                let list = read_trimmed(&dir.join("cpulist"))?;
                Some((id, parse_cpulist(&list)))
            })
            .filter(|(_, cpus)| !cpus.is_empty())
            .collect();

        let mut cpus = active_cpus.clone();
        let mut all_packages = true;
        let mut all_cores = true;
        let mut all_caches = true;
        if cpus.is_empty() {
            cpus = nodes.iter().flat_map(|(_, c)| c.iter().copied()).collect();
            all_packages = false;
            all_cores = false;
            all_caches = false;
        }

        if cpus.is_empty() {
            return Err(TopologyError::new(format!(
                "no CPU under {}",
                display_root.display()
            )));
        }

        let probe_cpus = canonical(cpus.clone());
        let sysfs_hybrid = probe_sysfs_intel_hybrid(pmu_root, &probe_cpus);
        let hybrid_devices = pmu_root.parent().is_some_and(|devices| {
            devices.join("cpu_core").is_dir() || devices.join("cpu_atom").is_dir()
        });
        let incomplete_pmu = hybrid_devices && sysfs_hybrid.is_none();

        let smt_disabled = read_trimmed(&root.join("cpu/smt/active"))
            .and_then(|s| s.parse::<u32>().ok())
            == Some(0);
        if smt_disabled {
            all_cores = false;
        }

        let mut packages: Vec<(usize, usize)> = Vec::new();
        let mut package_of: Vec<Option<usize>> = vec![None; MAX_CPUS];
        let mut capacities: Vec<(usize, u64)> = Vec::new();
        let mut reading_capacity = true;
        let mut capacity_signal = false;
        let duplicate_cpus = active_cpus.windows(2).any(|pair| pair[0] == pair[1]);
        let mut cores: Vec<Vec<usize>> = Vec::new();
        for (cpu, dir) in &active {
            let topo = dir.join("topology");
            if all_packages {
                let package = if duplicate_cpus {
                    read_trimmed(&topo.join("physical_package_id"))
                        .and_then(|s| s.parse::<usize>().ok())
                } else if let Some(pkg) = package_of[*cpu] {
                    topo.join("physical_package_id").is_file().then_some(pkg)
                } else {
                    let pkg = read_trimmed(&topo.join("physical_package_id"))
                        .and_then(|s| s.parse::<usize>().ok());
                    if let Some(pkg) = pkg {
                        package_of[*cpu] = Some(pkg);
                        if let Some(list) = read_trimmed(&topo.join("core_siblings_list")) {
                            for c in parse_cpulist(&list) {
                                if active_cpus.binary_search(&c).is_ok() && package_of[c].is_none()
                                {
                                    package_of[c] = Some(pkg);
                                }
                            }
                        }
                    }
                    pkg
                };
                match package {
                    Some(pkg) => packages.push((pkg, *cpu)),
                    None => all_packages = false,
                }
            }
            if reading_capacity || duplicate_cpus {
                match read_trimmed(&dir.join("cpu_capacity")).and_then(|s| s.parse::<u64>().ok()) {
                    Some(cap) => {
                        capacities.push((*cpu, cap));
                        capacity_signal = true;
                    }
                    None => {
                        if !capacity_signal && dir.join("cpu_capacity").is_file() {
                            capacity_signal = true;
                        }
                        if !duplicate_cpus {
                            reading_capacity = false;
                        }
                    }
                }
            } else if !capacity_signal && dir.join("cpu_capacity").is_file() {
                // A capacity file after the first gap means the capacity data
                // is partial and cannot establish core kinds.
                capacity_signal = true;
            }
            if all_cores {
                match read_trimmed(&topo.join("core_cpus_list"))
                    .or_else(|| read_trimmed(&topo.join("thread_siblings_list")))
                {
                    Some(list) => cores.push(parse_cpulist(&list)),
                    None => all_cores = false,
                }
            }
        }

        let mut caches: Vec<Vec<usize>> = Vec::new();
        let mut llc_sizes: Vec<(usize, usize)> = Vec::new();
        let mut l2_sizes: Vec<(usize, usize)> = Vec::new();
        let mut groups: Vec<CacheGroup> = Vec::new();
        let mut group_of: Vec<Option<usize>> = vec![None; MAX_CPUS];
        let capacity_classes = classes_from_capacities(&probe_cpus, &capacities);
        let (host_hybrid, cpuid) = if sysfs_hybrid.is_none() && !incomplete_pmu {
            probe_host_x86_hybrid(root, host_root)
        } else {
            (false, CpuidProbe::NotProbed)
        };
        // Only PMU lists or CPUID establish core kinds for L2 reuse; capacity
        // classes are kept for placement, but capacity can put different core
        // kinds in one bucket. Incomplete hybrid PMU files, capacity data with
        // no core-kind signal, and a hybrid host with no class data at all
        // must not copy one core kind's L2 size to another. Duplicate CPU
        // directory ids also disable reuse so each directory is walked in
        // full.
        let allow_group_reuse = !incomplete_pmu
            && !capacity_signal
            && sysfs_hybrid.is_none()
            && !host_hybrid
            && !duplicate_cpus;
        for (cpu, dir) in &active {
            let cache_dir = dir.join("cache");
            if let Some(gid) = group_of[*cpu] {
                let group = &groups[gid];
                if group.shape.matches(&cache_dir) {
                    if let Some(bytes) = group.llc_bytes {
                        llc_sizes.push((*cpu, bytes));
                    }
                    if let Some(bytes) = group.l2_bytes {
                        l2_sizes.push((*cpu, bytes));
                    }
                    continue;
                }
            }
            let walk = walk_cache(dir);
            if let Some(shared) = &walk.last_shared {
                caches.push(shared.clone());
                if group_of[*cpu].is_none() {
                    // Reuse the walk across the sharing group only when the
                    // last-level size came from that same shared cache (or
                    // there is no size to reuse at all).
                    let reusable_sizes = match (walk.last_shared_index, walk.last_bytes_index) {
                        (Some(shared), Some(bytes)) => shared == bytes,
                        (Some(_), None) => walk.l2_bytes.is_none(),
                        _ => false,
                    };
                    let has_member = shared.iter().any(|&c| {
                        c != *cpu && active_cpus.binary_search(&c).is_ok() && group_of[c].is_none()
                    });
                    if allow_group_reuse && reusable_sizes && has_member && walk.complete {
                        let gid = groups.len();
                        let CacheWalk {
                            last_bytes,
                            l2_bytes,
                            shape,
                            ..
                        } = walk;
                        groups.push(CacheGroup {
                            llc_bytes: last_bytes,
                            l2_bytes,
                            shape,
                        });
                        for &c in shared {
                            if active_cpus.binary_search(&c).is_ok() && group_of[c].is_none() {
                                group_of[c] = Some(gid);
                            }
                        }
                    }
                }
            } else {
                all_caches = false;
            }
            if let Some(bytes) = walk.last_bytes {
                llc_sizes.push((*cpu, bytes));
            }
            if let Some(bytes) = walk.l2_bytes {
                l2_sizes.push((*cpu, bytes));
            }
        }

        let sockets = all_packages.then(|| {
            let mut ids: Vec<usize> = packages.iter().map(|&(p, _)| p).collect();
            ids.sort_unstable();
            ids.dedup();
            ids.iter()
                .map(|&id| {
                    packages
                        .iter()
                        .filter(|&&(p, _)| p == id)
                        .map(|&(_, c)| c)
                        .collect()
                })
                .collect()
        });
        let mut topology = Topology::assemble(
            cpus,
            sockets,
            (!nodes.is_empty()).then_some(nodes),
            all_caches.then_some(caches),
            all_cores.then_some(cores),
        )?;
        // Sizes only for CPUs the levels kept (`cpus` may have been replaced
        // by the nodes' lists above); `cpu_dirs` is ascending, so both are
        // sorted by CPU.
        let kept = |sizes: Vec<(usize, usize)>| -> Box<[(usize, usize)]> {
            sizes
                .into_iter()
                .filter(|(c, _)| topology.cpus.binary_search(c).is_ok())
                .collect()
        };
        topology.cache_bytes = kept(llc_sizes);
        topology.l2_bytes = kept(l2_sizes);
        if let Some(classes) = sysfs_hybrid.or(capacity_classes) {
            topology.set_perf_classes(classes);
        }
        Ok(SysfsResult { topology, cpuid })
    }

    /// A topology from its sets directly, for tests that inject a machine:
    /// `sockets` and `cores` as CPU sets, `nodes` as `(node id, CPUs)`, and
    /// `caches` as the CPUs that share a last-level cache (cut by the nodes
    /// here). `None` is a level the host does not report.
    ///
    /// Crate-private; [`Topology::from_cpu_sets`] is the public one.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn from_sets(
        sockets: Option<Vec<Vec<usize>>>,
        nodes: Option<Vec<(usize, Vec<usize>)>>,
        caches: Option<Vec<Vec<usize>>>,
        cores: Option<Vec<Vec<usize>>>,
    ) -> Result<Topology, TopologyError> {
        let cpus: Vec<usize> = [&sockets, &caches, &cores]
            .into_iter()
            .flatten()
            .flatten()
            .flatten()
            .copied()
            .chain(nodes.iter().flatten().flat_map(|(_, c)| c.iter().copied()))
            .collect();
        Topology::assemble(cpus, sockets, nodes, caches, cores)
    }

    /// A topology built from `CoreId` sets, for a host whose sysfs is wrong or
    /// missing (a VM, a container): hand the result to
    /// [`PoolBuilder::topology`](crate::PoolBuilder::topology).
    ///
    /// Each level is given as a list of sets of CPUs, every level over the
    /// same CPUs:
    ///
    /// * `sockets`: the CPUs of each socket;
    /// * `nodes`: the CPUs of each NUMA node. The `i`-th listed node is the
    ///   node numbered `i`; [`nodes`](Self::nodes) then lists them in the
    ///   order of their lowest CPU, whatever the order given here;
    /// * `caches`: the CPUs that share one last-level (L3) cache. A set that
    ///   spans two nodes is cut by the nodes, so a [domain](Self::domain_count)
    ///   never spans nodes;
    /// * `cores`: the hardware threads of each core (a core spanning two
    ///   cache domains is cut by them);
    /// * `cache_bytes`: optionally, `(cpu, bytes)` of the last-level cache
    ///   that CPU reaches, at most one entry per CPU, read back with
    ///   [`cache_bytes`](Self::cache_bytes).
    ///
    /// Every level must be given and must partition the same CPUs.
    ///
    /// # Errors
    ///
    /// A [`TopologyError`], never a panic, when a level is empty or holds an
    /// empty set, a CPU id is `1024` or more, a CPU is in two sets of one
    /// level or in no set of a level while another level lists it, a
    /// `cache_bytes` entry names an unlisted CPU, is repeated or is zero.
    ///
    /// # Examples
    ///
    /// Two sockets, one node each, two L3 domains per socket, SMT cores of two
    /// threads (CPUs `0..16`), the second node listed first:
    ///
    /// ```
    /// use threadteam::{CoreId, Topology};
    ///
    /// fn cpus(a: usize, b: usize) -> Vec<CoreId> {
    ///     (a..b).map(CoreId::new).collect()
    /// }
    /// let sockets = [cpus(0, 8), cpus(8, 16)];
    /// let nodes = [cpus(8, 16), cpus(0, 8)];
    /// let caches = [cpus(0, 4), cpus(4, 8), cpus(8, 12), cpus(12, 16)];
    /// let cores: Vec<Vec<CoreId>> = (0..8).map(|i| cpus(2 * i, 2 * i + 2)).collect();
    /// let t = Topology::from_cpu_sets(
    ///     &sockets.each_ref().map(Vec::as_slice),
    ///     &nodes.each_ref().map(Vec::as_slice),
    ///     &caches.each_ref().map(Vec::as_slice),
    ///     &cores.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    ///     &[(CoreId::new(0), 32 << 20)],
    /// )?;
    /// assert_eq!((t.socket_count(), t.node_count(), t.domain_count()), (2, 2, 4));
    /// let firsts: Vec<usize> = t.nodes().map(|(_, cpus)| cpus[0].get()).collect();
    /// assert_eq!(firsts, [0, 8]);
    /// assert_eq!(t.cache_bytes(CoreId::new(0)), Some(32 << 20));
    /// assert_eq!(t.cache_bytes(CoreId::new(1)), None);
    /// assert!(Topology::from_cpu_sets(&[], &[], &[], &[], &[]).is_err());
    /// # Ok::<(), threadteam::TopologyError>(())
    /// ```
    pub fn from_cpu_sets(
        sockets: &[&[CoreId]],
        nodes: &[&[CoreId]],
        caches: &[&[CoreId]],
        cores: &[&[CoreId]],
        cache_bytes: &[(CoreId, usize)],
    ) -> Result<Topology, TopologyError> {
        let level = |what: &str, sets: &[&[CoreId]]| -> Result<Vec<Vec<usize>>, TopologyError> {
            if sets.is_empty() {
                return Err(TopologyError::new(format!("no {what} set given")));
            }
            sets.iter()
                .map(|set| {
                    if set.is_empty() {
                        return Err(TopologyError::new(format!("an empty {what} set")));
                    }
                    if let Some(bad) = set.iter().find(|c| c.get() >= MAX_CPUS) {
                        return Err(TopologyError::new(format!(
                            "CPU {} in a {what} set is beyond the {MAX_CPUS} CPUs supported",
                            bad.get()
                        )));
                    }
                    Ok(set.iter().map(|c| c.get()).collect())
                })
                .collect()
        };
        let sockets = level("socket", sockets)?;
        let nodes: Vec<(usize, Vec<usize>)> =
            level("node", nodes)?.into_iter().enumerate().collect();
        let caches = level("cache", caches)?;
        let cores = level("core", cores)?;
        let mut bytes: Vec<(usize, usize)> = Vec::with_capacity(cache_bytes.len());
        for &(cpu, size) in cache_bytes {
            if size == 0 {
                return Err(TopologyError::new(format!(
                    "CPU {} has a zero cache size",
                    cpu.get()
                )));
            }
            bytes.push((cpu.get(), size));
        }
        bytes.sort_unstable();
        if let Some(w) = bytes.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(TopologyError::new(format!(
                "CPU {} has two cache sizes",
                w[0].0
            )));
        }
        let mut topology =
            Topology::from_sets(Some(sockets), Some(nodes), Some(caches), Some(cores))?;
        if let Some(&(cpu, _)) = bytes
            .iter()
            .find(|(cpu, _)| topology.cpus.binary_search(cpu).is_err())
        {
            return Err(TopologyError::new(format!(
                "a cache size names CPU {cpu}, which is in no set"
            )));
        }
        topology.cache_bytes = bytes.into();
        Ok(topology)
    }

    /// The size in bytes of the last-level cache `cpu` reaches, when this
    /// topology was built with sizes ([`from_cpu_sets`](Self::from_cpu_sets))
    /// or read them from sysfs ([`detect`](Self::detect),
    /// [`from_sysfs`](Self::from_sysfs)); `None` for a CPU without one.
    pub fn cache_bytes(&self, cpu: CoreId) -> Option<usize> {
        self.cache_bytes
            .binary_search_by_key(&cpu.get(), |&(c, _)| c)
            .ok()
            .map(|i| self.cache_bytes[i].1)
    }

    /// This topology with the L2 sizes `l2_bytes` (`(cpu, bytes)`, at most one
    /// entry per CPU), read back with [`l2_bytes`](Self::l2_bytes). A topology
    /// from [`from_cpu_sets`](Self::from_cpu_sets) has none until given here;
    /// the workspace cap of a [`Team`](crate::Team) uses them
    /// ([`Team::workspace_stats`](crate::Team::workspace_stats)).
    ///
    /// # Errors
    ///
    /// A [`TopologyError`] when an entry names a CPU this topology does not
    /// list, is repeated or is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{CoreId, Topology};
    /// let c = CoreId::new;
    /// let t = Topology::from_cpu_sets(&[&[c(0), c(1)]], &[&[c(0), c(1)]], &[&[c(0), c(1)]], &[&[c(0)], &[c(1)]], &[])?
    ///     .with_l2_bytes(&[(c(0), 1 << 20)])?;
    /// assert_eq!(t.l2_bytes(c(0)), Some(1 << 20));
    /// assert_eq!(t.l2_bytes(c(1)), None);
    /// # Ok::<(), threadteam::TopologyError>(())
    /// ```
    pub fn with_l2_bytes(
        mut self,
        l2_bytes: &[(CoreId, usize)],
    ) -> Result<Topology, TopologyError> {
        let mut bytes: Vec<(usize, usize)> = Vec::with_capacity(l2_bytes.len());
        for &(cpu, size) in l2_bytes {
            if size == 0 {
                return Err(TopologyError::new(format!(
                    "CPU {} has a zero L2 size",
                    cpu.get()
                )));
            }
            if self.cpus.binary_search(&cpu.get()).is_err() {
                return Err(TopologyError::new(format!(
                    "an L2 size names CPU {}, which is in no set",
                    cpu.get()
                )));
            }
            bytes.push((cpu.get(), size));
        }
        bytes.sort_unstable();
        if let Some(w) = bytes.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(TopologyError::new(format!(
                "CPU {} has two L2 sizes",
                w[0].0
            )));
        }
        self.l2_bytes = bytes.into();
        Ok(self)
    }

    /// The size in bytes of the L2 cache `cpu` reaches: read from sysfs by
    /// [`detect`](Self::detect), or given to
    /// [`with_l2_bytes`](Self::with_l2_bytes); `None` when unknown.
    pub fn l2_bytes(&self, cpu: CoreId) -> Option<usize> {
        self.l2_bytes
            .binary_search_by_key(&cpu.get(), |&(c, _)| c)
            .ok()
            .map(|i| self.l2_bytes[i].1)
    }

    /// The last-level cache bytes of domain `i` (the `i`-th
    /// [`DomainKey`](crate::DomainKey)): the size of any of its CPUs, `0`
    /// when unknown.
    pub(crate) fn domain_llc_bytes(&self, i: usize) -> usize {
        self.caches
            .get(i)
            .and_then(|d| d.cpus.iter().find_map(|&c| self.cache_bytes(CoreId(c))))
            .unwrap_or(0)
    }

    /// Test support: the last-level cache size of every CPU.
    #[cfg(all(test, feature = "parallel"))]
    pub(crate) fn with_llc_bytes_everywhere(mut self, bytes: usize) -> Topology {
        self.cache_bytes = self.cpus.iter().map(|&c| (c, bytes)).collect();
        self
    }

    /// The largest L2 size of any CPU, `0` when unknown.
    pub(crate) fn max_l2_bytes(&self) -> usize {
        self.l2_bytes.iter().map(|&(_, b)| b).max().unwrap_or(0)
    }

    /// One socket, one NUMA domain (node 0) and one cache domain over `cpus`,
    /// each CPU its own core.
    fn single(cpus: Vec<usize>) -> Topology {
        let cpus = canonical(cpus);
        let core_ids: Box<[CoreId]> = cpus.iter().map(|&c| CoreId(c)).collect();
        let count = cpus.len();
        Topology {
            sockets: Box::new([cpus.clone()]),
            numa: Box::new([NumaDomain {
                node: 0,
                socket: 0,
                ordered: core_ids.clone(),
                cpus: cpus.clone(),
            }]),
            caches: Box::new([CacheDomain {
                node: 0,
                cpus: cpus.clone(),
            }]),
            cores: cpus.iter().map(|&c| Box::from([c])).collect(),
            cache_bytes: Box::default(),
            l2_bytes: Box::default(),
            perf_classes: Box::new([core_ids]),
            perf_class_counts: Box::new([count]),
            cpus,
        }
    }

    /// Builds the levels over `cpus`, collapsing each missing one into the next
    /// coarser one, cutting cache domains by nodes and cores by cache domains.
    fn assemble(
        cpus: Vec<usize>,
        sockets: Option<Vec<Vec<usize>>>,
        nodes: Option<Vec<(usize, Vec<usize>)>>,
        caches: Option<Vec<Vec<usize>>>,
        cores: Option<Vec<Vec<usize>>>,
    ) -> Result<Topology, TopologyError> {
        let cpus = canonical(cpus);
        if cpus.is_empty() {
            return Err(TopologyError::new("no CPU"));
        }
        let sockets = match sockets {
            Some(sets) => partition("socket", &cpus, sets)?,
            None => vec![cpus.clone()],
        };
        let mut numa: Vec<NumaDomain> = match nodes {
            Some(nodes) => {
                let ids: Vec<usize> = nodes.iter().map(|&(id, _)| id).collect();
                let mut sets: Vec<(usize, CpuSet)> = ids
                    .into_iter()
                    .zip(partition_keep_order(
                        "node",
                        &cpus,
                        nodes.into_iter().map(|(_, c)| c).collect(),
                    )?)
                    .collect();
                sets.sort_by_key(|(_, set)| set[0]);
                sets.into_iter()
                    .map(|(node, cpus)| NumaDomain {
                        node,
                        socket: index_of(&sockets, cpus[0]),
                        ordered: Box::default(),
                        cpus,
                    })
                    .collect()
            }
            None => sockets
                .iter()
                .enumerate()
                .map(|(i, set)| NumaDomain {
                    node: i,
                    socket: i,
                    ordered: Box::default(),
                    cpus: set.clone(),
                })
                .collect(),
        };
        let numa_sets: Vec<CpuSet> = numa.iter().map(|d| d.cpus.clone()).collect();
        let cache_sets = match caches {
            Some(sets) => refine(&partition("last-level cache", &cpus, sets)?, &numa_sets),
            None => numa_sets.clone(),
        };
        let caches: Vec<CacheDomain> = cache_sets
            .iter()
            .map(|set| CacheDomain {
                node: numa[index_of(&numa_sets, set[0])].node,
                cpus: set.clone(),
            })
            .collect();
        let cores = match cores {
            Some(sets) => refine(&partition("core", &cpus, sets)?, &cache_sets),
            None => cpus.iter().map(|&c| Box::from([c])).collect(),
        };
        for domain in &mut numa {
            // Locality order: the node's cores grouped by cache domain, the
            // hardware threads of one core adjacent.
            let mut mine: Vec<&CpuSet> = cores
                .iter()
                .filter(|core| domain.cpus.binary_search(&core[0]).is_ok())
                .collect();
            mine.sort_by_key(|core| index_of(&cache_sets, core[0]));
            domain.ordered = mine
                .into_iter()
                .flat_map(|core| core.iter().map(|&c| CoreId(c)))
                .collect();
        }
        let all_core_ids: Box<[CoreId]> = cpus.iter().map(|&c| CoreId(c)).collect();
        let cpu_count = cpus.len();
        Ok(Topology {
            cpus,
            sockets: sockets.into(),
            numa: numa.into(),
            caches: caches.into(),
            cores: cores.into(),
            cache_bytes: Box::default(),
            l2_bytes: Box::default(),
            perf_classes: Box::new([all_core_ids]),
            perf_class_counts: Box::new([cpu_count]),
        })
    }

    /// The number of NUMA nodes (one per socket when the host reports no
    /// nodes).
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(threadteam::Topology::detect().node_count() >= 1);
    /// ```
    pub fn node_count(&self) -> usize {
        self.numa.len()
    }

    /// The number of domains: last-level-cache sharing sets intersected with
    /// one NUMA node (the [`DomainKey`](crate::DomainKey)s a region's map can
    /// name).
    ///
    /// # Examples
    ///
    /// ```
    /// let t = threadteam::Topology::detect();
    /// assert!(t.domain_count() >= t.node_count());
    /// ```
    pub fn domain_count(&self) -> usize {
        self.caches.len()
    }

    /// The number of sockets.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(threadteam::Topology::detect().socket_count() >= 1);
    /// ```
    pub fn socket_count(&self) -> usize {
        self.sockets.len()
    }

    /// The NUMA nodes with the CPUs each may use, in locality order: the
    /// cores of a last-level-cache domain together, the hardware threads of a
    /// core adjacent.
    ///
    /// Nodes come in the order of their lowest CPU, which is the order of
    /// [`NodeKey`] indices a region's map uses and the order `domain_count`
    /// counts in: the `i`-th item is the node that the `i`-th
    /// [`Topology::node_count`] slot names. On a pool built with
    /// [`PoolBuilder::cpus`](crate::PoolBuilder::cpus), [`Pool::topology`](crate::Pool::topology)
    /// holds only those CPUs, so a node with none of them is absent and the
    /// slices hold only the allowed ones. A CPU this topology does not
    /// classify (one the sets of the topology never listed) is left out of
    /// every slice.
    ///
    /// # Examples
    ///
    /// ```
    /// let t = threadteam::Topology::detect();
    /// assert_eq!(t.nodes().count(), t.node_count());
    /// assert!(t.nodes().all(|(_, cpus)| !cpus.is_empty()));
    /// ```
    pub fn nodes(&self) -> impl Iterator<Item = (NodeKey, &[CoreId])> + '_ {
        self.numa
            .iter()
            .enumerate()
            .map(|(i, d)| (NodeKey::from_index(i), &*d.ordered))
    }

    /// The CPUs of each performance class, fastest first (`PerfClass` `0`
    /// first), each slice ascending by OS CPU id.
    ///
    /// A host that reports no performance-class distinction collapses to one
    /// class containing all CPUs, next to the existing collapse of an unplaced
    /// region to one [`DomainKey::UNKNOWN`](crate::DomainKey::UNKNOWN) domain
    /// with [`PerfClass::UNKNOWN`]. On platforms that report multiple classes
    /// as counts without OS CPU affinity (such as Apple Silicon macOS), this
    /// iterator is empty; read [`perf_class_counts`](Self::perf_class_counts)
    /// there.
    ///
    /// # Examples
    ///
    /// ```
    /// let t = threadteam::Topology::detect();
    /// assert!(t.perf_classes().all(|(_, cpus)| !cpus.is_empty()));
    /// ```
    pub fn perf_classes(&self) -> impl Iterator<Item = (PerfClass, &[CoreId])> + '_ {
        self.perf_classes
            .iter()
            .enumerate()
            .map(|(i, cpus)| (PerfClass::from_index(i), &**cpus))
    }

    /// Logical CPUs per performance class, fastest first; always non-empty.
    ///
    /// A host that reports no performance-class distinction collapses to one
    /// class containing all CPUs, next to the existing collapse of an unplaced
    /// region to one [`DomainKey::UNKNOWN`](crate::DomainKey::UNKNOWN) domain.
    /// Known on macOS too (via `hw.nperflevels` and
    /// `hw.perflevelN.logicalcpu`), where OS CPU ids per class are not.
    ///
    /// # Examples
    ///
    /// ```
    /// let t = threadteam::Topology::detect();
    /// assert!(!t.perf_class_counts().is_empty());
    /// assert!(t.perf_class_counts().iter().all(|&n| n > 0));
    /// ```
    pub fn perf_class_counts(&self) -> &[usize] {
        &self.perf_class_counts
    }

    /// The performance class of `cpu`, or [`PerfClass::UNKNOWN`] when this
    /// topology does not map OS CPU ids to classes or does not list `cpu`.
    pub(crate) fn perf_class_of(&self, cpu: CoreId) -> PerfClass {
        self.perf_classes
            .iter()
            .position(|cpus| cpus.binary_search(&cpu).is_ok())
            .map_or(PerfClass::UNKNOWN, PerfClass::from_index)
    }

    /// Replaces the performance classes with `classes` (fastest first, each
    /// non-empty and sorted ascending, partitioning `self.cpus`).
    fn set_perf_classes(&mut self, classes: Vec<Vec<usize>>) {
        let mut classes: Vec<Box<[CoreId]>> = classes
            .into_iter()
            .filter(|c| !c.is_empty())
            .map(|mut c| {
                c.sort_unstable();
                c.dedup();
                c.into_iter().map(CoreId).collect()
            })
            .collect();
        if classes.is_empty() {
            return;
        }
        // Keep rank below `PerfClass::UNKNOWN` (`u8::MAX`).
        let max_classes = u8::MAX as usize;
        if classes.len() > max_classes {
            let mut tail: Vec<CoreId> = classes
                .drain(max_classes - 1..)
                .flat_map(|c| c.into_vec())
                .collect();
            tail.sort_unstable();
            tail.dedup();
            classes.push(tail.into());
        }
        self.perf_class_counts = classes.iter().map(|c| c.len()).collect();
        self.perf_classes = classes.into();
    }

    /// Test support: attaches synthetic performance classes (fastest first) to
    /// a topology.
    #[cfg(test)]
    pub(crate) fn with_perf_classes(
        mut self,
        classes: Vec<Vec<usize>>,
    ) -> Result<Topology, TopologyError> {
        let sets = partition_keep_order("performance class", &self.cpus, classes)?;
        self.set_perf_classes(sets.into_iter().map(Vec::from).collect());
        Ok(self)
    }

    /// This topology cut to the CPUs `allowed` (OS ids): every level keeps
    /// only those CPUs and drops the sets that become empty, so node, domain
    /// and socket counts are those of the subset. A CPU this topology does not
    /// list is not classified and is left out; when none is listed, the subset
    /// is one socket, one node and one domain over `allowed`.
    pub(crate) fn restricted(&self, allowed: &[usize]) -> Topology {
        let keep = |set: &[usize]| -> Vec<usize> {
            set.iter()
                .copied()
                .filter(|c| allowed.contains(c))
                .collect()
        };
        let cpus = keep(&self.cpus);
        if cpus.is_empty() {
            return Topology::single(allowed.to_vec());
        }
        let nonempty = |sets: Vec<Vec<usize>>| -> Vec<Vec<usize>> {
            sets.into_iter().filter(|s| !s.is_empty()).collect()
        };
        let nodes: Vec<(usize, Vec<usize>)> = self
            .numa
            .iter()
            .map(|d| (d.node, keep(&d.cpus)))
            .filter(|(_, c)| !c.is_empty())
            .collect();
        let cache_bytes: Box<[(usize, usize)]> = self
            .cache_bytes
            .iter()
            .copied()
            .filter(|(c, _)| cpus.binary_search(c).is_ok())
            .collect();
        let l2_bytes: Box<[(usize, usize)]> = self
            .l2_bytes
            .iter()
            .copied()
            .filter(|(c, _)| cpus.binary_search(c).is_ok())
            .collect();
        let perf_classes: Box<[Box<[CoreId]>]> = self
            .perf_classes
            .iter()
            .map(|class| {
                class
                    .iter()
                    .copied()
                    .filter(|c| cpus.binary_search(&c.get()).is_ok())
                    .collect::<Box<[CoreId]>>()
            })
            .filter(|class| !class.is_empty())
            .collect();
        let perf_class_counts: Box<[usize]> = if !perf_classes.is_empty() {
            perf_classes.iter().map(|c| c.len()).collect()
        } else if cpus.len() == self.cpus.len() {
            self.perf_class_counts.clone()
        } else {
            Box::new([cpus.len()])
        };
        Topology::assemble(
            cpus,
            Some(nonempty(self.sockets.iter().map(|s| keep(s)).collect())),
            Some(nodes),
            Some(nonempty(
                self.caches.iter().map(|d| keep(&d.cpus)).collect(),
            )),
            Some(nonempty(self.cores.iter().map(|s| keep(s)).collect())),
        )
        .map(|mut t| {
            t.cache_bytes = cache_bytes;
            t.l2_bytes = l2_bytes;
            if !perf_classes.is_empty() {
                t.perf_classes = perf_classes;
                t.perf_class_counts = perf_class_counts;
            } else if t.cpus.len() == self.cpus.len() {
                t.perf_classes = Box::default();
                t.perf_class_counts = perf_class_counts;
            }
            t
        })
        .unwrap_or_else(|_| Topology::single(allowed.to_vec()))
    }

    /// Every CPU of the machine, as OS CPU ids, ascending.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn cpus(&self) -> &[usize] {
        &self.cpus
    }

    /// The sockets, each as its OS CPU ids, in the order of their lowest CPU.
    pub(crate) fn sockets(&self) -> &[Box<[usize]>] {
        &self.sockets
    }

    /// The NUMA domains, in the order of their lowest CPU.
    pub(crate) fn numa_domains(&self) -> &[NumaDomain] {
        &self.numa
    }

    /// The last-level-cache domains (L3 ∩ node), in the order of their lowest
    /// CPU.
    pub(crate) fn cache_domains(&self) -> &[CacheDomain] {
        &self.caches
    }

    /// The cores, each as the OS CPU ids of its hardware threads, in the order
    /// of their lowest CPU.
    pub(crate) fn cores(&self) -> &[Box<[usize]>] {
        &self.cores
    }
}

/// `cpus` sorted, deduplicated and cut at [`MAX_CPUS`].
fn canonical(mut cpus: Vec<usize>) -> CpuSet {
    cpus.retain(|&c| c < MAX_CPUS);
    cpus.sort_unstable();
    cpus.dedup();
    cpus.into()
}

/// The index of the set of `sets` that holds `cpu` (`sets` partition the CPUs).
fn index_of(sets: &[CpuSet], cpu: usize) -> usize {
    sets.iter()
        .position(|s| s.binary_search(&cpu).is_ok())
        .unwrap_or(0)
}

/// `sets` deduplicated and checked to partition `cpus`, in the order of their
/// lowest CPU. Sets repeated verbatim (sysfs lists a shared set once per CPU)
/// count once.
fn partition(
    what: &str,
    cpus: &[usize],
    sets: Vec<Vec<usize>>,
) -> Result<Vec<CpuSet>, TopologyError> {
    let mut sets: Vec<CpuSet> = sets
        .into_iter()
        .map(canonical)
        .filter(|s| !s.is_empty())
        .collect();
    sets.sort();
    sets.dedup();
    let mut sets = partition_keep_order(what, cpus, sets.into_iter().map(Vec::from).collect())?;
    sets.sort_by_key(|s| s[0]);
    Ok(sets)
}

/// `sets` canonicalized and checked to partition `cpus`, in the given order.
fn partition_keep_order(
    what: &str,
    cpus: &[usize],
    sets: Vec<Vec<usize>>,
) -> Result<Vec<CpuSet>, TopologyError> {
    let sets: Vec<CpuSet> = sets.into_iter().map(canonical).collect();
    let mut seen = vec![false; cpus.last().map_or(0, |&c| c + 1)];
    for set in &sets {
        if set.is_empty() {
            return Err(TopologyError::new(format!("an empty {what} set")));
        }
        for &cpu in set.iter() {
            if cpus.binary_search(&cpu).is_err() {
                return Err(TopologyError::new(format!(
                    "{what} names CPU {cpu}, which does not exist"
                )));
            }
            if std::mem::replace(&mut seen[cpu], true) {
                return Err(TopologyError::new(format!(
                    "CPU {cpu} is in two {what} sets"
                )));
            }
        }
    }
    if let Some(&cpu) = cpus.iter().find(|&&c| !seen[c]) {
        return Err(TopologyError::new(format!("CPU {cpu} is in no {what} set")));
    }
    Ok(sets)
}

/// The nonempty intersections of `fine` with `coarse`, in the order of their
/// lowest CPU: each result lies in one set of `coarse`.
fn refine(fine: &[CpuSet], coarse: &[CpuSet]) -> Vec<CpuSet> {
    let mut out: Vec<CpuSet> = Vec::new();
    for f in fine {
        for c in coarse {
            let cut: CpuSet = f
                .iter()
                .copied()
                .filter(|cpu| c.binary_search(cpu).is_ok())
                .collect();
            if !cut.is_empty() {
                out.push(cut);
            }
        }
    }
    out.sort_by_key(|s| s[0]);
    out
}

/// The cache index directories of a [`walk_cache`], so a covered CPU can
/// reuse the walk only when its cache tree has the same shape: the same index
/// directories and all four attribute files in each of them.
struct CacheShape {
    index_ids: Vec<usize>,
}

fn dir_readable(dir: &Path) -> bool {
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        if !std::fs::metadata(dir).is_ok_and(|meta| meta.is_dir()) {
            return false;
        }
        let Ok(path) = CString::new(dir.as_os_str().as_bytes()) else {
            return false;
        };
        // SAFETY: `path` is a valid NUL-terminated path, `AT_FDCWD` names the
        // current directory, and `faccessat` only checks the calling thread's
        // effective access rights.
        unsafe { libc::faccessat(libc::AT_FDCWD, path.as_ptr(), libc::R_OK, libc::AT_EACCESS) == 0 }
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    {
        let _ = dir;
        true
    }
}

impl CacheShape {
    fn matches(&self, cache_dir: &Path) -> bool {
        if !dir_readable(cache_dir) {
            return false;
        }
        // Sparse indices beyond the representative's highest + 1 are the
        // documented reuse assumption; a covered CPU's tree is checked through
        // that bound.
        let max = self.index_ids.iter().copied().max().unwrap_or(0);
        for id in 0..=max.saturating_add(1) {
            let expected = self.index_ids.binary_search(&id).is_ok();
            let actual = cache_dir.join(format!("index{id}")).is_dir();
            if actual != expected {
                return false;
            }
        }
        for &id in &self.index_ids {
            let index = cache_dir.join(format!("index{id}"));
            for attr in ["type", "level", "size", "shared_cpu_list"] {
                if !index.join(attr).is_file() {
                    return false;
                }
            }
        }
        true
    }
}

/// The facts one walk of a CPU's `cache/index*` yields.
struct CacheWalk {
    last_shared: Option<Vec<usize>>,
    last_shared_index: Option<usize>,
    last_bytes: Option<usize>,
    last_bytes_index: Option<usize>,
    l2_bytes: Option<usize>,
    complete: bool,
    shape: CacheShape,
}

struct CacheGroup {
    llc_bytes: Option<usize>,
    l2_bytes: Option<usize>,
    shape: CacheShape,
}

/// Walks `dir/cache/index*` once and derives the three cache facts separately:
/// the highest `Unified` cache with a usable sharing list, the highest with a
/// usable size, and the L2 size (preferring `Unified` over `Data`).
fn walk_cache(dir: &Path) -> CacheWalk {
    let cache = dir.join("cache");
    let indices = numbered(&cache, "index");
    let index_ids: Vec<usize> = indices.iter().map(|&(id, _)| id).collect();
    let complete = !indices.is_empty()
        && indices.iter().all(|(_, index)| {
            ["type", "level", "size", "shared_cpu_list"]
                .into_iter()
                .all(|attr| index.join(attr).is_file())
        });
    struct Unified {
        level: u32,
        size: Option<usize>,
        shared: Option<Vec<usize>>,
    }
    let mut unified: Vec<(usize, Unified)> = Vec::new();
    let mut data: Vec<PathBuf> = Vec::new();
    for (id, index) in indices {
        let type_text = read_trimmed(&index.join("type"));
        match type_text.as_deref() {
            Some("Unified") => {
                let level = read_trimmed(&index.join("level")).and_then(|s| s.parse::<u32>().ok());
                let Some(level) = level else {
                    continue;
                };
                let size_text = read_trimmed(&index.join("size"));
                let size = size_text.and_then(|s| parse_cache_size(&s));
                let shared_text = read_trimmed(&index.join("shared_cpu_list"));
                let shared = shared_text.map(|s| parse_cpulist(&s));
                unified.push((
                    id,
                    Unified {
                        level,
                        size,
                        shared,
                    },
                ));
            }
            Some("Data") => data.push(index),
            _ => {}
        }
    }
    let last_shared_entry = unified
        .iter()
        .filter_map(|(id, u)| Some((*id, u.level, u.shared.as_ref()?)))
        .max_by_key(|&(_, level, _)| level);
    let (last_shared_index, last_shared) = match last_shared_entry {
        Some((id, _, shared)) => (Some(id), Some(shared.clone())),
        None => (None, None),
    };
    let last_bytes_entry = unified
        .iter()
        .filter_map(|(id, u)| Some((*id, u.level, u.size?)))
        .max_by_key(|&(_, level, _)| level);
    let (last_bytes_index, last_bytes) = match last_bytes_entry {
        Some((id, _, bytes)) => (Some(id), Some(bytes)),
        None => (None, None),
    };
    let unified_l2 = unified
        .iter()
        .filter_map(|(_, u)| {
            if u.level != 2 {
                return None;
            }
            u.size
        })
        .next_back();
    let l2_bytes = match unified_l2 {
        Some(bytes) => Some(bytes),
        None => {
            let mut best = None;
            for index in data {
                let level_text = read_trimmed(&index.join("level"));
                let level = level_text.and_then(|s| s.parse::<u32>().ok());
                if level != Some(2) {
                    continue;
                }
                let size_text = read_trimmed(&index.join("size"));
                if let Some(bytes) = size_text.and_then(|s| parse_cache_size(&s)) {
                    best = Some(bytes);
                }
            }
            best
        }
    };
    CacheWalk {
        last_shared,
        last_shared_index,
        last_bytes,
        last_bytes_index,
        l2_bytes,
        complete,
        shape: CacheShape { index_ids },
    }
}

/// The CPUs that share the last-level unified cache of the CPU at `dir`
/// (`cpu/cpuN`): the `Unified` `cache/index*` of the highest `level`.
#[cfg(test)]
fn last_level_cache(dir: &Path) -> Option<Vec<usize>> {
    numbered(&dir.join("cache"), "index")
        .into_iter()
        .filter_map(|(_, index)| {
            if read_trimmed(&index.join("type"))? != "Unified" {
                return None;
            }
            let level: u32 = read_trimmed(&index.join("level"))?.parse().ok()?;
            let shared = parse_cpulist(&read_trimmed(&index.join("shared_cpu_list"))?);
            Some((level, shared))
        })
        .max_by_key(|&(level, _)| level)
        .map(|(_, shared)| shared)
}

/// Parses a sysfs cache `size` (`"32768K"`, `"36M"`, `"512"`) into bytes.
fn parse_cache_size(s: &str) -> Option<usize> {
    let s = s.trim();
    let (digits, unit) = match s.char_indices().find(|(_, c)| !c.is_ascii_digit()) {
        Some((i, _)) => s.split_at(i),
        None => (s, ""),
    };
    let n: usize = digits.parse().ok()?;
    let mult = match unit.trim() {
        "" => 1,
        "K" | "k" => 1 << 10,
        "M" | "m" => 1 << 20,
        "G" | "g" => 1 << 30,
        "T" | "t" => 1 << 40,
        _ => return None,
    };
    n.checked_mul(mult).filter(|&b| b > 0)
}

/// The size of the last-level unified cache of the CPU at `dir`.
#[cfg(test)]
fn last_level_cache_bytes(dir: &Path) -> Option<usize> {
    numbered(&dir.join("cache"), "index")
        .into_iter()
        .filter_map(|(_, index)| {
            if read_trimmed(&index.join("type"))? != "Unified" {
                return None;
            }
            let level: u32 = read_trimmed(&index.join("level"))?.parse().ok()?;
            Some((
                level,
                parse_cache_size(&read_trimmed(&index.join("size"))?)?,
            ))
        })
        .max_by_key(|&(level, _)| level)
        .map(|(_, bytes)| bytes)
}

/// The size of the level-2 cache of the CPU at `dir`: the `Unified` one when
/// the CPU exposes it, else the `Data` one, whatever the index order.
#[cfg(test)]
fn l2_cache_bytes(dir: &Path) -> Option<usize> {
    numbered(&dir.join("cache"), "index")
        .into_iter()
        .filter_map(|(_, index)| {
            let preference = match read_trimmed(&index.join("type"))?.as_str() {
                "Unified" => 1,
                "Data" => 0,
                _ => return None,
            };
            if read_trimmed(&index.join("level"))?.parse::<u32>().ok()? != 2 {
                return None;
            }
            Some((
                preference,
                parse_cache_size(&read_trimmed(&index.join("size"))?)?,
            ))
        })
        .max_by_key(|&(preference, _)| preference)
        .map(|(_, bytes)| bytes)
}

#[cfg(test)]
thread_local! {
    /// `(file open attempts, directory listing attempts)` of the current test thread.
    static SYSFS_STATS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
fn bump_file_read() {
    SYSFS_STATS.with(|s| {
        let (files, listings) = s.get();
        s.set((files + 1, listings));
    });
}

#[cfg(test)]
fn bump_dir_listing() {
    SYSFS_STATS.with(|s| {
        let (files, listings) = s.get();
        s.set((files, listings + 1));
    });
}

#[cfg(test)]
fn reset_sysfs_stats() {
    SYSFS_STATS.with(|s| s.set((0, 0)));
}

#[cfg(test)]
fn sysfs_stats() -> (usize, usize) {
    SYSFS_STATS.with(|s| s.get())
}

/// The entries `<prefix><n>` of `dir`, by ascending `n`.
fn numbered(dir: &Path, prefix: &str) -> Vec<(usize, PathBuf)> {
    #[cfg(test)]
    bump_dir_listing();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<(usize, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let id = entry
                .file_name()
                .to_str()?
                .strip_prefix(prefix)?
                .parse::<usize>()
                .ok()?;
            Some((id, entry.path()))
        })
        .filter(|&(id, _)| id < MAX_CPUS)
        .collect();
    out.sort_by_key(|&(id, _)| id);
    out
}

fn read_trimmed(path: &Path) -> Option<String> {
    #[cfg(test)]
    bump_file_read();
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_owned())
}

/// Parses a sysfs CPU list (`"0-3,8,10-11"`). Malformed pieces are skipped;
/// ids at or past [`MAX_CPUS`] are dropped.
fn parse_cpulist(list: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for piece in list.trim().split(',').filter(|p| !p.is_empty()) {
        let mut ends = piece.splitn(2, '-').map(|n| n.trim().parse::<usize>());
        match (ends.next(), ends.next()) {
            (Some(Ok(lo)), None) if lo < MAX_CPUS => cpus.push(lo),
            (Some(Ok(lo)), Some(Ok(hi))) if lo <= hi && lo < MAX_CPUS => {
                cpus.extend(lo..=hi.min(MAX_CPUS - 1));
            }
            _ => {}
        }
    }
    cpus
}

/// Reads Intel hybrid PMU lists (`cpu_core/cpus` and `cpu_atom/cpus`, siblings
/// of `/sys/devices/system` under `/sys/devices`). Returns `Some([core, atom])`
/// when both files exist and partition `cpus` into two nonempty classes.
fn probe_sysfs_intel_hybrid(root: &Path, cpus: &[usize]) -> Option<Vec<Vec<usize>>> {
    let devices = root.parent()?;
    let core_list = read_trimmed(&devices.join("cpu_core/cpus"))?;
    let atom_list = read_trimmed(&devices.join("cpu_atom/cpus"))?;
    let filter = |list: &str| -> Vec<usize> {
        let mut set: Vec<usize> = parse_cpulist(list)
            .into_iter()
            .filter(|c| cpus.binary_search(c).is_ok())
            .collect();
        set.sort_unstable();
        set.dedup();
        set
    };
    let core = filter(&core_list);
    let atom = filter(&atom_list);
    if core.is_empty() || atom.is_empty() {
        return None;
    }
    if core.iter().any(|c| atom.binary_search(c).is_ok()) {
        return None;
    }
    if core.len() + atom.len() != cpus.len() {
        return None;
    }
    Some(vec![core, atom])
}

/// Groups `cpus` by descending `cpu_capacity` value when every CPU in `cpus`
/// reports a capacity and at least two distinct values exist.
fn classes_from_capacities(cpus: &[usize], capacities: &[(usize, u64)]) -> Option<Vec<Vec<usize>>> {
    let kept: Vec<(usize, u64)> = capacities
        .iter()
        .copied()
        .filter(|(c, _)| cpus.binary_search(c).is_ok())
        .collect();
    if kept.len() != cpus.len() {
        return None;
    }
    let mut distinct: Vec<u64> = kept.iter().map(|&(_, cap)| cap).collect();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() < 2 {
        return None;
    }
    // Fastest (largest capacity) first.
    distinct.reverse();
    let classes: Vec<Vec<usize>> = distinct
        .into_iter()
        .map(|cap| {
            kept.iter()
                .filter(|&&(_, c)| c == cap)
                .map(|&(cpu, _)| cpu)
                .collect()
        })
        .collect();
    Some(classes)
}

/// Whether the thread may execute CPUID: Linux `ARCH_GET_CPUID` returns the
/// enabled bit directly (0 or 1); an error is treated as disabled.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn x86_cpuid_enabled() -> bool {
    const ARCH_GET_CPUID: libc::c_long = 0x1011;
    // SAFETY: `arch_prctl(ARCH_GET_CPUID)` only reads the thread's state.
    let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_GET_CPUID, 0 as libc::c_ulong) };
    rc == 1
}

/// The status cannot be queried through libc on 32-bit x86; assume CPUID is
/// enabled as before.
#[cfg(all(target_os = "linux", target_arch = "x86"))]
fn x86_cpuid_enabled() -> bool {
    true
}

/// Whether CPUID advertises a hybrid x86 part (leaf 7 bit 15). The caller
/// must have checked [`x86_cpuid_enabled`].
#[cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]
fn x86_hybrid_advertised() -> bool {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::__cpuid_count;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::__cpuid_count;

    // SAFETY: `__cpuid_count` is an unsafe x86 intrinsic; CPUID leaf 0 is always present.
    #[allow(unused_unsafe)]
    let max_leaf = unsafe { __cpuid_count(0, 0).eax };
    if max_leaf < 7 {
        return false;
    }
    // SAFETY: `__cpuid_count` is an unsafe x86 intrinsic; leaf 7 exists after the check.
    #[allow(unused_unsafe)]
    let edx7 = unsafe { __cpuid_count(7, 0).edx };
    (edx7 & (1 << 15)) != 0
}

/// Whether `root/cpu` is on a live sysfs filesystem (also when bind-mounted
/// at an alternate path), not a recorded fixture tree.
#[cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]
fn is_live_sysfs(root: &Path) -> bool {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    const SYSFS_MAGIC: u64 = 0x6265_6572;
    let cpu = root.join("cpu");
    let Ok(path) = CString::new(cpu.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: zeroed `statfs` is valid output for `statfs`, and `path` is a
    // valid NUL-terminated path.
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(path.as_ptr(), &mut stat) } != 0 {
        return false;
    }
    stat.f_type as u64 == SYSFS_MAGIC
}

/// Returns whether the host is a hybrid x86 part without touching the calling
/// thread's affinity mask, and whether `detect` should still run the leaf
/// `0x1A` classification scan. CPUID describes the running host, so it is
/// consulted only for the host's own sysfs root, never for a fixture tree.
#[cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]
fn probe_host_x86_hybrid(root: &Path, host_root: bool) -> (bool, CpuidProbe) {
    if !host_root && !is_live_sysfs(root) {
        return (false, CpuidProbe::Skip);
    }
    if !x86_cpuid_enabled() {
        // Without CPUID the core kinds cannot be established; walk every CPU
        // rather than reuse one core kind's L2 size for another.
        return (true, CpuidProbe::Skip);
    }
    if !x86_hybrid_advertised() {
        return (false, CpuidProbe::Skip);
    }
    (true, CpuidProbe::Classify)
}

#[cfg(not(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64"))))]
fn probe_host_x86_hybrid(_root: &Path, _host_root: bool) -> (bool, CpuidProbe) {
    (false, CpuidProbe::Skip)
}

/// Probes Intel hybrid core types via CPUID leaf `0x1A` (`EAX[31:24]`: `0x40`
/// Core, `0x20` Atom) on Linux x86/x86_64 when CPUID leaf `0x07` bit 15
/// advertises a hybrid part and every CPU in `cpus` is in the calling thread's
/// affinity mask. Restores the calling thread's affinity mask before returning.
#[cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]
fn probe_x86_cpuid_hybrid(cpus: &[usize]) -> Option<Vec<Vec<usize>>> {
    if !x86_cpuid_enabled() || !x86_hybrid_advertised() {
        return None;
    }
    probe_x86_cpuid_hybrid_classified(cpus)
}

/// Classifies CPUs when the caller already checked CPUID is enabled and the
/// hybrid bit is advertised.
#[cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]
fn probe_x86_cpuid_hybrid_classified(cpus: &[usize]) -> Option<Vec<Vec<usize>>> {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::__cpuid_count;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::__cpuid_count;
    use std::mem;

    // SAFETY: `__cpuid_count` is an unsafe x86 intrinsic; CPUID leaf 0 is always present.
    #[allow(unused_unsafe)]
    let max_leaf = unsafe { __cpuid_count(0, 0).eax };
    if max_leaf < 0x1A {
        return None;
    }

    // Save the calling thread's affinity mask and restore it on drop.
    struct RestoreMask(libc::cpu_set_t);
    impl Drop for RestoreMask {
        fn drop(&mut self) {
            // SAFETY: restores the valid `cpu_set_t` read from `sched_getaffinity`.
            unsafe {
                libc::sched_setaffinity(0, mem::size_of::<libc::cpu_set_t>(), &self.0);
            }
        }
    }

    // SAFETY: plain zeroed `cpu_set_t` populated by `sched_getaffinity`.
    let mut saved = unsafe { mem::zeroed::<libc::cpu_set_t>() };
    // SAFETY: `saved` is a valid `cpu_set_t` for pid 0 (calling thread).
    if unsafe { libc::sched_getaffinity(0, mem::size_of::<libc::cpu_set_t>(), &mut saved) } != 0 {
        return None;
    }
    let setsize = libc::CPU_SETSIZE as usize;
    if cpus.iter().any(|&c| {
        c >= setsize
            || !unsafe {
                // SAFETY: `c < CPU_SETSIZE` and `saved` is valid.
                libc::CPU_ISSET(c, &saved)
            }
    }) {
        return None;
    }

    let _restore = RestoreMask(saved);
    let mut tagged: Vec<(usize, u8)> = Vec::with_capacity(cpus.len());
    for &cpu in cpus {
        // SAFETY: `cpu < CPU_SETSIZE` verified above.
        let ok = unsafe {
            let mut one = mem::zeroed::<libc::cpu_set_t>();
            libc::CPU_ZERO(&mut one);
            libc::CPU_SET(cpu, &mut one);
            libc::sched_setaffinity(0, mem::size_of::<libc::cpu_set_t>(), &one) == 0
        };
        if !ok {
            return None;
        }
        // SAFETY: `__cpuid_count` is an unsafe x86 intrinsic; leaf 0x1A was checked above.
        #[allow(unused_unsafe)]
        let core_type = unsafe { (__cpuid_count(0x1A, 0).eax >> 24) as u8 };
        if core_type == 0 {
            return None;
        }
        tagged.push((cpu, core_type));
    }

    let mut distinct: Vec<u8> = tagged.iter().map(|&(_, ty)| ty).collect();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() < 2 {
        return None;
    }
    // Descending puts Intel Core (`0x40`) before Intel Atom (`0x20`).
    distinct.reverse();
    let classes: Vec<Vec<usize>> = distinct
        .into_iter()
        .map(|ty| {
            tagged
                .iter()
                .filter(|&&(_, t)| t == ty)
                .map(|&(cpu, _)| cpu)
                .collect()
        })
        .collect();
    Some(classes)
}

/// Reads per-performance-class logical CPU counts on Apple targets via
/// `sysctlbyname("hw.nperflevels")` and `hw.perflevelN.logicalcpu` (level `0`
/// is the fastest).
#[cfg(target_vendor = "apple")]
fn probe_apple_perf_levels() -> Option<Vec<usize>> {
    use std::ffi::{CStr, CString};

    fn sysctl_u32(name: &CStr) -> Option<u32> {
        let mut val: u32 = 0;
        let mut size = std::mem::size_of::<u32>();
        // SAFETY: `name` is NUL-terminated; `val` and `size` match `u32`.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut val as *mut u32).cast::<libc::c_void>(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && size == std::mem::size_of::<u32>()).then_some(val)
    }

    let nlevels = sysctl_u32(c"hw.nperflevels")?;
    if nlevels == 0 || nlevels >= u8::MAX as u32 {
        return None;
    }
    let mut counts = Vec::with_capacity(nlevels as usize);
    for level in 0..nlevels {
        let key = CString::new(format!("hw.perflevel{level}.logicalcpu")).ok()?;
        let count = sysctl_u32(&key)? as usize;
        if count == 0 {
            return None;
        }
        counts.push(count);
    }
    Some(counts)
}

#[cfg(test)]
mod tests;
