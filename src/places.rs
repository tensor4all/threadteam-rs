//! Places and `proc_bind`: which CPUs form one place, and how a region's
//! participants are assigned to places (threadteam-rs#88 §2–§4, v1
//! specification §3.2).
//!
//! This module holds the types and the pure placement computation only. A
//! [`Places`] kind is resolved against a [`Topology`] and the leader's affinity
//! mask `S` into a [`PlaceList`]: the places of one nesting level, each a set
//! of **positions in `S`** (never OS CPU ids), in ascending order. A partition
//! is a contiguous run of that list. [`assign`] maps participant `i` of `T` to
//! a place of the partition and to the subpartition its own children inherit,
//! following OpenMP 5.x `proc_bind`:
//!
//! - `primary`: every participant on the parent's place; the partition is
//!   inherited unchanged.
//! - `close`, `T <= P`: participant `i` on the `i`-th place after the parent's
//!   place, wrapping inside the partition; the partition is inherited
//!   unchanged.
//! - `spread`, `T <= P`: the partition is cut into `T` subpartitions of
//!   `floor(P/T)` or `ceil(P/T)` consecutive places. Participant 0 stays on the
//!   parent's place, in the subpartition that holds it; participant `i` takes
//!   the first place of the `i`-th subpartition after that one, wrapping. Each
//!   participant inherits its subpartition.
//! - `close` and `spread`, `T > P`: **consecutive participants share a
//!   place.** Each place receives `floor(T/P)` or `ceil(T/P)` participants with
//!   consecutive numbers; the first block goes to the parent's place and the
//!   following blocks to the following places, wrapping inside the partition.
//!   The first `T mod P` blocks are the larger ones. Under `spread` each
//!   participant inherits its single place as its subpartition, under `close`
//!   the whole partition.
//!
//! The computation is closed-form per participant and allocates nothing:
//! [`assign`] answers one participant, [`assign_into`] fills a caller-provided
//! slice. Only [`Places::resolve`] allocates, once, when a pool is built.
//!
//! `ProcBind::Auto` and `ProcBind::Unpinned` have no [`Policy`] of their own:
//! `Auto` is resolved to `Close` or `Spread` by [`ProcBind::resolve`] before
//! placement, and `Unpinned` places nothing.

// The pool consumes this module in the next phase of #88; until then only the
// tests reach the crate-private part.
#![cfg_attr(not(test), allow(dead_code))]

use std::fmt;

use crate::topology::Topology;

/// OpenMP's place kinds: which CPUs of the leader's mask form one place.
///
/// The abstract kinds are read from the pool's [`Topology`]; a CPU of the mask
/// the topology does not classify is a place of its own.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Places {
    /// One CPU per place.
    Threads,
    /// One core per place, with the core's SMT siblings together.
    Cores,
    /// One last-level-cache domain (L3 ∩ NUMA node) per place.
    LlCaches,
    /// One NUMA node per place.
    NumaDomains,
    /// One socket per place.
    Sockets,
    /// Explicit places, like an explicit `OMP_PLACES` list: each inner list
    /// holds the positions in the leader's mask `S` that form one place. A
    /// position `i` stands for the CPU `S[i]`, never for an OS CPU id, so a
    /// place never leaves `S`. Places must be non-empty and disjoint.
    List(Vec<Vec<usize>>),
}

/// OpenMP 5.x `proc_bind`, plus one value OpenMP does not have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProcBind {
    /// Every participant on the parent's place.
    Primary,
    /// Participants on consecutive places starting at the parent's place,
    /// inside the partition.
    Close,
    /// Participants on even subpartitions of the partition.
    Spread,
    /// **The extension.** `Close` when the participants fit in the CPUs of the
    /// leader's domain inside the partition, `Spread` otherwise.
    ///
    /// # Resolution
    ///
    /// `Auto` is resolved to `Close` or `Spread` when a region's place map is
    /// built ([`Pool::domain_map`](crate::Pool::domain_map),
    /// [`Exec::placed`](crate::Exec::placed)); the map then describes the
    /// concrete binding, never `Auto`. The test uses the pool's
    /// [`auto_domain`](crate::Pool::auto_domain) (one NUMA node by default,
    /// [`DomainLevel::NumaDomain`]): the *domain* is the set of that level
    /// holding the leader's CPU, and its *capacity* is the number of its CPUs
    /// that lie inside the partition. A region of `width <= capacity` resolves
    /// to `Close`, a wider one to `Spread`.
    ///
    /// - **Outermost level** (a default `Exec::new(&pool, n)` with no clause,
    ///   whose first level is `Auto`): the partition is the whole first place
    ///   list, i.e. every CPU of the pool's topology, and the leader sits on
    ///   the first place. A region that fits one domain stays inside it
    ///   (sharing its cache and memory); a wider one is spread so that every
    ///   domain it needs gets members.
    /// - **Inside a region that already has a concrete clause:** `Auto` does
    ///   not look at the clause, it inherits what the clause left: the
    ///   partition and the parent place `assign` hands to the participant. The
    ///   capacity is counted over that partition only, so a child region of a
    ///   `Spread` parent, whose partition is one domain's places, resolves
    ///   against that domain and stays `Close` inside it, while under a
    ///   `Close` or `Primary` parent (partition inherited unchanged) it
    ///   resolves as at the outermost level.
    ///
    /// Why: the test needs only the topology, the partition and the width, so
    /// the map is the same however the region is reached and `assign`'s rule
    /// is unchanged. The children of a placed region
    /// ([`Exec::fork`](crate::Exec::fork), [`Exec::fork_sized`](crate::Exec::fork_sized))
    /// inherit as described: the partition is the hull of what their
    /// participants were left, expressed in the places of the next level, and
    /// the parent place is their leader's own place.
    Auto,
    /// Do not pin: participants keep the mask they already have.
    Unpinned,
}

impl ProcBind {
    /// The placement rule this value applies directly: `None` for `Auto`,
    /// which must first be resolved against a domain, and for `Unpinned`.
    pub(crate) fn policy(self) -> Option<Policy> {
        match self {
            ProcBind::Primary => Some(Policy::Primary),
            ProcBind::Close => Some(Policy::Close),
            ProcBind::Spread => Some(Policy::Spread),
            ProcBind::Auto | ProcBind::Unpinned => None,
        }
    }

    /// The concrete rule this value applies to `width` participants placed
    /// over `partition` of `list`, the leader on place `parent`: `policy()`
    /// for the concrete values, the `auto_domain` test for `Auto`, `None` for
    /// `Unpinned` and when the leader's CPU is unknown.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve(
        self,
        level: DomainLevel,
        topology: &Topology,
        mask: &[usize],
        list: &PlaceList,
        partition: Partition,
        parent: usize,
        width: usize,
    ) -> Option<Policy> {
        if self != ProcBind::Auto {
            return self.policy();
        }
        let leader = *mask.get(*list.place(parent).first()?)?;
        let domain: &[usize] = match level {
            DomainLevel::NumaDomain => topology
                .numa_domains()
                .iter()
                .map(|d| d.cpus())
                .find(|c| c.contains(&leader))?,
            DomainLevel::LlCache => topology
                .cache_domains()
                .iter()
                .map(|d| d.cpus())
                .find(|c| c.contains(&leader))?,
            DomainLevel::Socket => topology
                .sockets()
                .iter()
                .map(|c| &c[..])
                .find(|c| c.contains(&leader))?,
        };
        let capacity: usize = (partition.start..partition.start + partition.len)
            .flat_map(|i| list.place(i))
            .filter(|&&pos| mask.get(pos).is_some_and(|c| domain.contains(c)))
            .count();
        Some(if width <= capacity {
            Policy::Close
        } else {
            Policy::Spread
        })
    }
}

/// The level [`ProcBind::Auto`] tests a region's width against
/// ([`PoolBuilder::auto_domain`](crate::PoolBuilder::auto_domain)).
///
/// It changes only what `Auto` tests; the definition of a domain used for
/// placement reports and for working memory (one last-level-cache sharing set
/// inside one NUMA node) does not change with it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DomainLevel {
    /// One NUMA node.
    #[default]
    NumaDomain,
    /// One last-level-cache domain (L3 ∩ NUMA node).
    LlCache,
    /// One socket.
    Socket,
}

/// A resolved placement rule: the three `proc_bind` values that place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Policy {
    Primary,
    Close,
    Spread,
}

/// Why a [`Places`] value does not resolve against a mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PlacesError {
    /// The mask is empty, or an explicit list holds no place.
    NoPlace,
    /// An explicit place holds no position.
    EmptyPlace(usize),
    /// An explicit position is not a position of the mask.
    OutOfMask { position: usize, mask_len: usize },
    /// An explicit position is in two places.
    Overlap(usize),
}

impl fmt::Display for PlacesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlacesError::NoPlace => f.write_str("no place"),
            PlacesError::EmptyPlace(p) => write!(f, "place {p} holds no position"),
            PlacesError::OutOfMask { position, mask_len } => {
                write!(
                    f,
                    "position {position} is outside a mask of {mask_len} CPUs"
                )
            }
            PlacesError::Overlap(pos) => write!(f, "position {pos} is in two places"),
        }
    }
}

/// The places of one nesting level over the leader's mask `S`: each place a
/// set of positions in `S`, ascending; places in the order of their lowest
/// position. Built once (it allocates); read by index afterwards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PlaceList {
    places: Box<[Box<[usize]>]>,
}

impl PlaceList {
    /// The number of places.
    pub(crate) fn len(&self) -> usize {
        self.places.len()
    }

    /// The positions in `S` of place `i`, ascending.
    pub(crate) fn place(&self, i: usize) -> &[usize] {
        &self.places[i]
    }

    /// The whole list as one partition.
    pub(crate) fn full(&self) -> Partition {
        Partition {
            start: 0,
            len: self.places.len(),
        }
    }
}

impl Places {
    /// The places of this kind over `mask`, the leader's affinity mask as
    /// ascending OS CPU ids, classified by `topology`.
    ///
    /// Cold path: called when a pool is built, never per region.
    pub(crate) fn resolve(
        &self,
        topology: &Topology,
        mask: &[usize],
    ) -> Result<PlaceList, PlacesError> {
        if mask.is_empty() {
            return Err(PlacesError::NoPlace);
        }
        let mut places: Vec<Box<[usize]>> = match self {
            Places::Threads => (0..mask.len()).map(|i| Box::from([i])).collect(),
            Places::Cores => by_sets(mask, topology.cores().iter().map(|s| &s[..])),
            Places::LlCaches => by_sets(mask, topology.cache_domains().iter().map(|d| d.cpus())),
            Places::NumaDomains => by_sets(mask, topology.numa_domains().iter().map(|d| d.cpus())),
            Places::Sockets => by_sets(mask, topology.sockets().iter().map(|s| &s[..])),
            Places::List(list) => return explicit(list, mask.len()),
        };
        places.sort_by_key(|p| p[0]);
        Ok(PlaceList {
            places: places.into(),
        })
    }
}

/// One place per set of `sets` that meets `mask` (its positions in `mask`),
/// plus one place per CPU of `mask` no set holds.
fn by_sets<'a>(mask: &[usize], sets: impl Iterator<Item = &'a [usize]>) -> Vec<Box<[usize]>> {
    let mut covered = vec![false; mask.len()];
    let mut places: Vec<Box<[usize]>> = sets
        .filter_map(|set| {
            let place: Box<[usize]> = mask
                .iter()
                .enumerate()
                .filter(|(_, cpu)| set.binary_search(cpu).is_ok())
                .map(|(i, _)| i)
                .collect();
            for &i in place.iter() {
                covered[i] = true;
            }
            (!place.is_empty()).then_some(place)
        })
        .collect();
    places.extend(
        covered
            .iter()
            .enumerate()
            .filter(|(_, &c)| !c)
            .map(|(i, _)| Box::from([i])),
    );
    places
}

/// An explicit list checked against a mask of `mask_len` CPUs, each place
/// sorted, places kept in the caller's order.
fn explicit(list: &[Vec<usize>], mask_len: usize) -> Result<PlaceList, PlacesError> {
    if list.is_empty() {
        return Err(PlacesError::NoPlace);
    }
    let mut seen = vec![false; mask_len];
    let mut places = Vec::with_capacity(list.len());
    for (p, place) in list.iter().enumerate() {
        if place.is_empty() {
            return Err(PlacesError::EmptyPlace(p));
        }
        let mut sorted = place.clone();
        sorted.sort_unstable();
        for &position in &sorted {
            let slot = seen
                .get_mut(position)
                .ok_or(PlacesError::OutOfMask { position, mask_len })?;
            if *slot {
                return Err(PlacesError::Overlap(position));
            }
            *slot = true;
        }
        places.push(sorted.into_boxed_slice());
    }
    Ok(PlaceList {
        places: places.into(),
    })
}

/// A place partition: the places `start..start + len` of a [`PlaceList`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Partition {
    pub(crate) start: usize,
    pub(crate) len: usize,
}

impl Partition {
    fn contains(self, place: usize) -> bool {
        place >= self.start && place - self.start < self.len
    }
}

/// Where one participant is placed: its place (an index into the
/// [`PlaceList`]) and the partition its own children inherit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Assignment {
    pub(crate) place: usize,
    pub(crate) partition: Partition,
}

/// The block that item `x` of `items` falls in, when `items` are cut into
/// `blocks` consecutive blocks of `floor(items/blocks)` or
/// `ceil(items/blocks)`, the first `items mod blocks` being the larger.
/// Requires `blocks <= items` and `x < items`.
fn block_of(x: usize, items: usize, blocks: usize) -> usize {
    let q = items / blocks;
    let r = items % blocks;
    let big = r * (q + 1);
    if x < big {
        x / (q + 1)
    } else {
        r + (x - big) / q
    }
}

/// The first item of block `k` (see [`block_of`]) and its length.
fn block_span(k: usize, items: usize, blocks: usize) -> (usize, usize) {
    let q = items / blocks;
    let r = items % blocks;
    (k * q + k.min(r), q + usize::from(k < r))
}

/// The place of participant `i` of `t` under `policy`, in `partition`, whose
/// parent sits on place `parent`; `None` when `i >= t`, the partition is empty
/// or `parent` lies outside it.
///
/// Pure and allocation-free; see the module documentation for the rules.
pub(crate) fn assign(
    policy: Policy,
    partition: Partition,
    parent: usize,
    t: usize,
    i: usize,
) -> Option<Assignment> {
    if i >= t || !partition.contains(parent) {
        return None;
    }
    let p = partition.len;
    let rel = parent - partition.start;
    let at = |k: usize| partition.start + (rel + k) % p;
    let single = |place: usize| Partition {
        start: place,
        len: 1,
    };
    Some(match policy {
        Policy::Primary => Assignment {
            place: parent,
            partition,
        },
        Policy::Close if t <= p => Assignment {
            place: at(i),
            partition,
        },
        Policy::Spread if t <= p => {
            let k0 = block_of(rel, p, t);
            let k = (k0 + i) % t;
            let (first, len) = block_span(k, p, t);
            Assignment {
                place: if i == 0 {
                    parent
                } else {
                    partition.start + first
                },
                partition: Partition {
                    start: partition.start + first,
                    len,
                },
            }
        }
        // T > P: consecutive participants share a place (OpenMP 5.x).
        Policy::Close => Assignment {
            place: at(block_of(i, t, p)),
            partition,
        },
        Policy::Spread => {
            let place = at(block_of(i, t, p));
            Assignment {
                place,
                partition: single(place),
            }
        }
    })
}

/// The partition a child region inherits, expressed in the places of the next
/// nesting level.
///
/// `parts` are the partitions (of `from`) its participants inherited from the
/// parent assignment and `place` the place (of `from`) of the child's leader.
/// The child's partition is the smallest run of `to` places meeting the
/// positions of the hull of `parts`; its parent place is the `to` place that
/// holds the leader's lowest position. `None` when `parts` is empty or a
/// partition is empty or out of range.
pub(crate) fn inherit_partition(
    from: &PlaceList,
    to: &PlaceList,
    parts: impl Iterator<Item = Partition>,
    place: usize,
) -> Option<(Partition, usize)> {
    let (mut lo, mut hi) = (usize::MAX, 0usize);
    for part in parts {
        if part.len == 0 || part.start + part.len > from.len() {
            return None;
        }
        lo = lo.min(part.start);
        hi = hi.max(part.start + part.len);
    }
    if lo >= hi || place >= from.len() {
        return None;
    }
    let in_hull = |pos: usize| (lo..hi).any(|i| from.place(i).contains(&pos));
    let mut meets = (0..to.len()).filter(|&j| to.place(j).iter().any(|&p| in_hull(p)));
    let first = meets.next()?;
    let last = meets.next_back().unwrap_or(first);
    let leader = *from.place(place).first()?;
    let parent = (first..=last).find(|&j| to.place(j).contains(&leader))?;
    Some((
        Partition {
            start: first,
            len: last - first + 1,
        },
        parent,
    ))
}

/// [`assign`] for every participant `0..out.len()`, into `out`. Returns
/// `false`, leaving `out` unspecified, when the partition is empty or `parent`
/// lies outside it.
pub(crate) fn assign_into(
    policy: Policy,
    partition: Partition,
    parent: usize,
    out: &mut [Assignment],
) -> bool {
    let t = out.len();
    for (i, slot) in out.iter_mut().enumerate() {
        match assign(policy, partition, parent, t, i) {
            Some(a) => *slot = a,
            None => return false,
        }
    }
    true
}

#[cfg(test)]
pub(crate) mod tests;
