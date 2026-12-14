//! The per-participant place map of a region (v1 specification §3.3,
//! threadteam-rs#88 decision D6), and the one function that resolves a
//! region's placement.
//!
//! A region's placement is resolved by [`Placer`], a pure function of the
//! leader's affinity mask `S`, the pool's [`Topology`], the places of the
//! region's nesting level, the region's `proc_bind` value and its width (plus,
//! for a child region, the partition and parent place it inherited). Its result,
//! a [`Resolved`], is read both by a root team scope, which pins member `k` onto
//! participant `k`'s CPU, and by the map accessors (`Exec::places`,
//! `TeamExec::places`, ...): the map always says where pinning puts the
//! participants, and a region that pins nobody reports one
//! [`DomainKey::UNKNOWN`] domain.
//!
//! Resolutions are cached in the pool ([`Placer`]), keyed by their inputs, and
//! the children of a placed region are cached in the parent's [`Resolved`]; a
//! hit is a read lock, a key comparison and an `Arc` clone, so reading the map
//! of a fresh token, forking a placed token and opening a root scope allocate
//! nothing once the inputs have been seen. A miss allocates the entry, once per
//! distinct input; each cache keeps a bounded number of entries.
//!
//! No OS CPU id leaves this module: a node or a domain is an opaque key.

use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use crate::pin::MAX_CPUS;
use crate::places::{
    assign, inherit_partition, Assignment, DomainLevel, Partition, PlaceList, Places, Policy,
    ProcBind,
};
use crate::topology::Topology;

macro_rules! opaque_key {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name(u32);

        impl $name {
            /// The key of a participant that is not pinned, or whose CPU the
            /// topology does not classify.
            pub const UNKNOWN: $name = $name(u32::MAX);

            /// The key of the `i`-th item of its level, in topology order.
            pub(crate) fn from_index(i: usize) -> $name {
                $name(i as u32)
            }

            /// The index of the key among its level's items, `None` for
            /// [`Self::UNKNOWN`].
            pub(crate) fn index(self) -> Option<usize> {
                (!self.is_unknown()).then_some(self.0 as usize)
            }

            /// Whether this is [`Self::UNKNOWN`].
            pub fn is_unknown(self) -> bool {
                self == Self::UNKNOWN
            }
        }
    };
}

opaque_key! {
    /// An opaque key of a NUMA node of the pool's [`Topology`]: `Copy`, `Eq`,
    /// carrying no OS id.
    NodeKey
}
opaque_key! {
    /// An opaque key of a domain (one last-level-cache sharing set inside one
    /// NUMA node) of the pool's [`Topology`]: `Copy`, `Eq`, carrying no OS id.
    DomainKey
}

/// Where one participant of a region sits (§3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParticipantPlace {
    /// The NUMA node of the participant's CPU.
    pub node: NodeKey,
    /// The domain of the participant's CPU.
    pub domain: DomainKey,
    /// The participant's number among the region's participants in the same
    /// domain, `0..domain_width`, in participant order.
    pub domain_rank: usize,
    /// How many of the region's participants are in this domain.
    pub domain_width: usize,
}

/// The leader's affinity mask `S`, as a set of OS CPU ids below
/// [`MAX_CPUS`]: part of a cache key, built on the stack and compared without
/// allocating.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct MaskKey([u64; MAX_CPUS / 64]);

impl MaskKey {
    /// No CPU: the mask of a region that is placed nowhere.
    pub(crate) const EMPTY: MaskKey = MaskKey([0; MAX_CPUS / 64]);

    /// The set of `cpus` (OS ids); ids at or past [`MAX_CPUS`] are ignored.
    pub(crate) fn from_cpus(cpus: impl IntoIterator<Item = usize>) -> MaskKey {
        let mut bits = [0u64; MAX_CPUS / 64];
        for cpu in cpus.into_iter().filter(|&c| c < MAX_CPUS) {
            bits[cpu / 64] |= 1 << (cpu % 64);
        }
        MaskKey(bits)
    }

    /// The CPUs in both sets.
    fn intersect(&self, other: &MaskKey) -> MaskKey {
        let mut bits = self.0;
        for (b, o) in bits.iter_mut().zip(other.0) {
            *b &= o;
        }
        MaskKey(bits)
    }

    /// The number of CPUs.
    fn count(&self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// The CPUs, ascending. Cold path: it allocates.
    fn to_vec(self) -> Vec<usize> {
        (0..MAX_CPUS)
            .filter(|&c| self.0[c / 64] & (1 << (c % 64)) != 0)
            .collect()
    }
}

/// What a root scope does with a [`Resolved`] placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Pin {
    /// Participant `k` on CPU `cpus[k]` (OS ids); `cpus[0]` is `S[0]`.
    Cpus(Box<[u16]>),
    /// Nothing is pinned: `Unpinned`, a region of one participant, places
    /// that do not resolve over `S`, or a child region (children select the
    /// members their parent placed; they re-bind nobody).
    Unpinned,
    /// Nothing is pinned because a participant would share a CPU: the mask or
    /// the partition holds fewer CPUs than the region has participants, or a
    /// place holds fewer CPUs than the participants assigned to it. Counted in
    /// `Pool::pin_skips` by a root scope.
    TooFew,
}

/// The inputs of one resolution.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Key {
    mask: MaskKey,
    depth: usize,
    /// The partition and parent place inherited from the parent region;
    /// `None` at the outermost level (the whole list, the leader on the place
    /// holding `S[0]`).
    origin: Option<(Partition, usize)>,
    bind: ProcBind,
    width: usize,
}

/// How a region is derived from a resolved parent, for the parent's cache.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Derive {
    /// The child of a split that takes participants `start..start + share`.
    Child { start: usize, share: usize },
    /// The first `k` participants, on the places they already have (a narrower
    /// token of a `Team`).
    Prefix(usize),
}

/// The most entries a cache keeps; the oldest goes first.
const MAPS_CAP: usize = 128;
const LISTS_CAP: usize = 16;
const DERIVED_CAP: usize = 64;

/// A resolved placement: the domain map of a region, what its children
/// inherit, and what a root scope pins.
pub(crate) struct Resolved {
    key: Key,
    /// The places of nesting level `key.depth` over the mask.
    list: Option<Arc<PlaceList>>,
    places: Box<[ParticipantPlace]>,
    /// Distinct domains, in order of first appearance in participant order.
    domains: Box<[DomainKey]>,
    /// Per participant, its index into `domains`.
    index: Box<[usize]>,
    /// Per participant, its place and the partition its children inherit,
    /// indexed into `list` (level `key.depth`); `None` when the region is
    /// placed nowhere or its members cannot be projected into `list`.
    assigns: Option<Box<[Assignment]>>,
    pin: Pin,
    /// The children and prefixes derived from this region, resolved once.
    derived: RwLock<Vec<(Derive, Arc<Resolved>)>>,
}

impl Resolved {
    /// The place of every participant, in participant order.
    pub(crate) fn places(&self) -> &[ParticipantPlace] {
        &self.places
    }

    /// The region's distinct domains, in order of first appearance.
    pub(crate) fn domains(&self) -> &[DomainKey] {
        &self.domains
    }

    /// The index of participant `p`'s domain in [`domains`](Self::domains).
    pub(crate) fn domain_index(&self, p: usize) -> Option<usize> {
        self.index.get(p).copied()
    }

    /// What a root scope pins.
    pub(crate) fn pin(&self) -> &Pin {
        &self.pin
    }

    /// The nesting level, partition and parent place this region inherited
    /// from its parent; `None` at the outermost level and for a region whose
    /// parent was placed nowhere.
    #[cfg_attr(not(all(test, feature = "parallel")), allow(dead_code))]
    pub(crate) fn inherited(&self) -> Option<(usize, Partition, usize)> {
        self.key
            .origin
            .map(|(part, parent)| (self.key.depth, part, parent))
    }

    /// A region of `key.width` participants placed nowhere: one unknown
    /// domain.
    fn unknown(key: Key, list: Option<Arc<PlaceList>>, pin: Pin) -> Resolved {
        let keys = vec![(NodeKey::UNKNOWN, DomainKey::UNKNOWN); key.width];
        Resolved::from_keys(key, list, &keys, None, pin)
    }

    fn from_keys(
        key: Key,
        list: Option<Arc<PlaceList>>,
        keys: &[(NodeKey, DomainKey)],
        assigns: Option<Box<[Assignment]>>,
        pin: Pin,
    ) -> Resolved {
        let mut domains: Vec<DomainKey> = Vec::new();
        let index: Vec<usize> = keys
            .iter()
            .map(|k| {
                domains.iter().position(|d| *d == k.1).unwrap_or_else(|| {
                    domains.push(k.1);
                    domains.len() - 1
                })
            })
            .collect();
        let mut width = vec![0usize; domains.len()];
        for &i in &index {
            width[i] += 1;
        }
        let mut rank = vec![0usize; domains.len()];
        let places = keys
            .iter()
            .zip(&index)
            .map(|(&(node, domain), &i)| {
                let domain_rank = rank[i];
                rank[i] += 1;
                ParticipantPlace {
                    node,
                    domain,
                    domain_rank,
                    domain_width: width[i],
                }
            })
            .collect();
        Resolved {
            key,
            list,
            places,
            domains: domains.into(),
            index: index.into(),
            assigns,
            pin,
            derived: RwLock::new(Vec::new()),
        }
    }

    /// The region derived from this one by `how`, from the cache or computed
    /// by `make` and kept.
    fn derive(&self, how: Derive, make: impl FnOnce() -> Resolved) -> Arc<Resolved> {
        if let Some(hit) = find(&self.derived, |(d, _)| *d == how) {
            return Arc::clone(&hit.1);
        }
        let made = Arc::new(make());
        let mut derived = self.derived.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = derived.iter().find(|(d, _)| *d == how) {
            return Arc::clone(&hit.1);
        }
        if derived.len() >= DERIVED_CAP {
            derived.remove(0);
        }
        derived.push((how, Arc::clone(&made)));
        made
    }
}

/// The first entry of `cache` that `hit` accepts, cloned under a read lock.
fn find<T: Clone>(cache: &RwLock<Vec<T>>, hit: impl Fn(&T) -> bool) -> Option<T> {
    cache
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .find(|e| hit(e))
        .cloned()
}

/// The map of a region with no pool (a serial token, a scope without a
/// pool): one participant, placed nowhere. Allocated once per process.
pub(crate) fn serial_map() -> Arc<Resolved> {
    static SERIAL: OnceLock<Arc<Resolved>> = OnceLock::new();
    Arc::clone(SERIAL.get_or_init(|| {
        Arc::new(Resolved::unknown(
            Key {
                mask: MaskKey::EMPTY,
                depth: 0,
                origin: None,
                bind: ProcBind::Unpinned,
                width: 1,
            },
            None,
            Pin::Unpinned,
        ))
    }))
}

/// A cached place list: the entry of `places`, the mask, and the list.
type ListEntry = (usize, MaskKey, Option<Arc<PlaceList>>);

/// A pool's placement settings and its cache of resolved placements.
pub(crate) struct Placer {
    topology: Topology,
    places: Box<[Places]>,
    binds: Box<[ProcBind]>,
    auto_domain: DomainLevel,
    /// The explicit CPU set of `PoolBuilder::cpus`: every region is placed
    /// over its leader's mask cut to this set. `None`: the mask itself.
    explicit: Option<MaskKey>,
    /// Place lists by (entry of `places`, mask); `None` for a list that does
    /// not resolve over the mask.
    lists: RwLock<Vec<ListEntry>>,
    maps: RwLock<Vec<Arc<Resolved>>>,
}

impl Placer {
    pub(crate) fn new(
        topology: Topology,
        places: &[Places],
        binds: &[ProcBind],
        auto_domain: DomainLevel,
    ) -> Placer {
        Placer {
            topology,
            places: places.into(),
            binds: binds.into(),
            auto_domain,
            explicit: None,
            lists: RwLock::new(Vec::new()),
            maps: RwLock::new(Vec::new()),
        }
    }

    /// Places every region over its leader's mask cut to `cpus` (OS ids).
    pub(crate) fn with_cpus(mut self, cpus: &[usize]) -> Placer {
        self.explicit = Some(MaskKey::from_cpus(cpus.iter().copied()));
        self
    }

    /// Whether the pool has an explicit CPU set (`PoolBuilder::cpus`).
    pub(crate) fn has_cpus(&self) -> bool {
        self.explicit.is_some()
    }

    /// The `proc_bind` entry of nesting level `depth`; the last entry serves
    /// every deeper level.
    pub(crate) fn bind(&self, depth: usize) -> ProcBind {
        self.binds
            .get(depth)
            .or_else(|| self.binds.last())
            .copied()
            .unwrap_or(ProcBind::Unpinned)
    }

    /// The outermost region of `width` participants placed by `bind`, led by
    /// the thread whose affinity mask is `mask` (`None`: unknown, so placed
    /// nowhere).
    pub(crate) fn root(
        &self,
        mask: Option<&MaskKey>,
        bind: ProcBind,
        width: usize,
    ) -> Arc<Resolved> {
        let mask = match (mask, bind) {
            // A region of one participant is placed only under an explicit set
            // (spec 3.4: a hard constraint "including at width one"); without
            // one there is nothing to pin.
            (Some(mask), _) if width >= 2 || self.explicit.is_some() => match &self.explicit {
                Some(allowed) => mask.intersect(allowed),
                None => *mask,
            },
            // Nothing to pin: the key does not depend on the mask.
            _ => MaskKey::EMPTY,
        };
        let bind = if mask == MaskKey::EMPTY {
            ProcBind::Unpinned
        } else {
            bind
        };
        self.resolve(Key {
            mask,
            depth: 0,
            origin: None,
            bind,
            width,
        })
    }

    /// `width` participants placed nowhere.
    pub(crate) fn unknown(&self, width: usize) -> Arc<Resolved> {
        self.root(None, ProcBind::Unpinned, width)
    }

    /// The region `base` stands for (same leader mask, level and inherited
    /// partition), placed by `bind` with `width` participants: a child after
    /// [`Exec::proc_bind`](crate::Exec::proc_bind).
    pub(crate) fn rebind(&self, base: &Resolved, bind: ProcBind, width: usize) -> Arc<Resolved> {
        if base.key.mask == MaskKey::EMPTY || (base.key.depth > 0 && base.key.origin.is_none()) {
            return self.unknown(width);
        }
        self.resolve(Key {
            bind,
            width,
            ..base.key
        })
    }

    /// The child region of `parent` that takes participants
    /// `start..start + share`: reports the places those participants actually
    /// inherited from `parent` (children select members and re-bind no thread),
    /// while projecting the place list, inherited partition and per-participant
    /// assignments into nesting level `parent.key.depth + 1` for
    /// [`Exec::proc_bind`](crate::Exec::proc_bind) and nested splits.
    pub(crate) fn child(&self, parent: &Resolved, start: usize, share: usize) -> Arc<Resolved> {
        parent.derive(Derive::Child { start, share }, || {
            let depth = parent.key.depth + 1;
            let nowhere = || {
                Resolved::unknown(
                    Key {
                        mask: MaskKey::EMPTY,
                        depth,
                        origin: None,
                        bind: ProcBind::Unpinned,
                        width: share,
                    },
                    None,
                    Pin::Unpinned,
                )
            };
            let Some(end) = start.checked_add(share) else {
                return nowhere();
            };
            if share == 0 {
                return nowhere();
            }
            let Some(slice) = parent.places.get(start..end) else {
                return nowhere();
            };
            let keys: Vec<(NodeKey, DomainKey)> =
                slice.iter().map(|p| (p.node, p.domain)).collect();
            let list = (parent.key.mask != MaskKey::EMPTY)
                .then(|| self.list(depth, &parent.key.mask))
                .flatten();
            let (origin, assigns) = match (&parent.assigns, &parent.list, &list) {
                (Some(parent_assigns), Some(parent_list), Some(next_list)) => {
                    match parent_assigns.get(start..end) {
                        Some(members) => {
                            let origin = inherit_partition(
                                parent_list,
                                next_list,
                                members.iter().map(|a| a.partition),
                                members[0].place,
                            );
                            let assigns = origin.and_then(|_| {
                                members
                                    .iter()
                                    .map(|a| {
                                        inherit_partition(
                                            parent_list,
                                            next_list,
                                            core::iter::once(a.partition),
                                            a.place,
                                        )
                                        .map(|(partition, place)| Assignment { place, partition })
                                    })
                                    .collect::<Option<Box<[Assignment]>>>()
                            });
                            (origin, assigns)
                        }
                        None => (None, None),
                    }
                }
                _ => (None, None),
            };
            let key = Key {
                mask: parent.key.mask,
                depth,
                origin,
                bind: self.bind(depth),
                width: share,
            };
            // Kept by the parent (`derive`), so a fork of a placed region
            // finds its children without a key search. `list` and `assigns`
            // belong to `key.depth` so nested splits and `Exec::proc_bind`
            // resolve against that level's places while `places` keeps the
            // members' actual inherited locations.
            Resolved::from_keys(key, list, &keys, assigns, Pin::Unpinned)
        })
    }

    /// The first `k` participants of `parent`, on the places they already
    /// have.
    pub(crate) fn prefix(&self, parent: &Arc<Resolved>, k: usize) -> Arc<Resolved> {
        if k >= parent.places.len() {
            return Arc::clone(parent);
        }
        parent.derive(Derive::Prefix(k), || {
            let keys: Vec<(NodeKey, DomainKey)> = parent.places[..k]
                .iter()
                .map(|p| (p.node, p.domain))
                .collect();
            Resolved::from_keys(
                Key {
                    width: k,
                    ..parent.key
                },
                parent.list.clone(),
                &keys,
                parent.assigns.as_ref().map(|a| a[..k].into()),
                Pin::Unpinned,
            )
        })
    }

    /// The cached resolution of `key`.
    fn resolve(&self, key: Key) -> Arc<Resolved> {
        if let Some(hit) = find(&self.maps, |r| r.key == key) {
            return hit;
        }
        let made = Arc::new(self.compute(key));
        let mut maps = self.maps.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = maps.iter().find(|r| r.key == key) {
            return Arc::clone(hit);
        }
        if maps.len() >= MAPS_CAP {
            maps.remove(0);
        }
        maps.push(Arc::clone(&made));
        made
    }

    /// The places of nesting level `depth` over `mask`, cached.
    fn list(&self, depth: usize, mask: &MaskKey) -> Option<Arc<PlaceList>> {
        let entry = depth.min(self.places.len().checked_sub(1)?);
        if let Some(hit) = find(&self.lists, |(e, m, _)| *e == entry && m == mask) {
            return hit.2;
        }
        let list = self.places[entry]
            .resolve(&self.topology, &mask.to_vec())
            .ok()
            .map(Arc::new);
        let mut lists = self.lists.write().unwrap_or_else(PoisonError::into_inner);
        if lists.len() >= LISTS_CAP {
            lists.remove(0);
        }
        lists.push((entry, *mask, list.clone()));
        list
    }

    /// Resolves `key`. Cold path: it allocates.
    ///
    /// The rule, in order: no mask or a root region of one participant places
    /// nowhere; a mask or partition holding fewer CPUs than participants is
    /// [`Pin::TooFew`]; `Unpinned` places nowhere; otherwise `places::assign`
    /// under the resolved policy (`Auto` by the pool's `auto_domain`,
    /// `Primary` pinned as `Close` from the leader's place) gives each
    /// participant a place, and the `j`-th participant on a place takes the
    /// place's `j`-th CPU in ascending order; a place with fewer CPUs than its
    /// participants is [`Pin::TooFew`].
    fn compute(&self, key: Key) -> Resolved {
        let unknown = |list: Option<Arc<PlaceList>>, pin: Pin| Resolved::unknown(key, list, pin);
        if key.mask == MaskKey::EMPTY
            || (key.origin.is_none() && key.width < 2 && self.explicit.is_none())
        {
            return unknown(None, Pin::Unpinned);
        }
        if key.mask.count() < key.width {
            return unknown(None, Pin::TooFew);
        }
        let Some(list) = self.list(key.depth, &key.mask) else {
            return unknown(None, Pin::Unpinned);
        };
        let (partition, parent) = match key.origin {
            Some(origin) => origin,
            // The leader sits on `S[0]`, position 0 of the mask.
            None => match (0..list.len()).find(|&i| list.place(i).contains(&0)) {
                Some(parent) => (list.full(), parent),
                None => return unknown(Some(list), Pin::Unpinned),
            },
        };
        if partition.len == 0
            || partition
                .start
                .checked_add(partition.len)
                .is_none_or(|end| end > list.len())
            || parent < partition.start
            || parent - partition.start >= partition.len
        {
            return unknown(Some(list), Pin::Unpinned);
        }
        let cpus_in: usize = (partition.start..partition.start + partition.len)
            .map(|i| list.place(i).len())
            .sum();
        if cpus_in < key.width {
            return unknown(Some(list), Pin::TooFew);
        }
        if key.bind == ProcBind::Unpinned {
            return unknown(Some(list), Pin::Unpinned);
        }
        let ids = key.mask.to_vec();
        let Some(policy) = key.bind.resolve(
            self.auto_domain,
            &self.topology,
            &ids,
            &list,
            partition,
            parent,
            key.width,
        ) else {
            return unknown(Some(list), Pin::Unpinned);
        };
        // `Primary` is pinned as `Close` from the leader's place, so the map
        // reports `Close` (docs/design/placement.md, "Divergences").
        let policy = match policy {
            Policy::Primary => Policy::Close,
            p => p,
        };
        let Some(assigns) = (0..key.width)
            .map(|i| assign(policy, partition, parent, key.width, i))
            .collect::<Option<Vec<_>>>()
        else {
            return unknown(Some(list), Pin::Unpinned);
        };
        let mut used = vec![0usize; list.len()];
        let mut cpus = Vec::with_capacity(key.width);
        for a in &assigns {
            let Some(&pos) = list.place(a.place).get(used[a.place]) else {
                return unknown(Some(list), Pin::TooFew);
            };
            used[a.place] += 1;
            cpus.push(ids[pos]);
        }
        let keys: Vec<(NodeKey, DomainKey)> = cpus.iter().map(|&c| self.keys_of(c)).collect();
        // Only the outermost region pins; a child selects the members its
        // parent placed and re-binds nobody.
        let pin = if key.origin.is_none() {
            Pin::Cpus(cpus.iter().map(|&c| c as u16).collect())
        } else {
            Pin::Unpinned
        };
        Resolved::from_keys(key, Some(list), &keys, Some(assigns.into()), pin)
    }

    /// The node and domain of OS CPU `cpu`.
    fn keys_of(&self, cpu: usize) -> (NodeKey, DomainKey) {
        let t = &self.topology;
        let node = t
            .numa_domains()
            .iter()
            .position(|d| d.cpus().binary_search(&cpu).is_ok())
            .map_or(NodeKey::UNKNOWN, NodeKey::from_index);
        let domain = t
            .cache_domains()
            .iter()
            .position(|d| d.cpus().binary_search(&cpu).is_ok())
            .map_or(DomainKey::UNKNOWN, DomainKey::from_index);
        (node, domain)
    }

    /// The outermost region over the explicit mask `cpus` (OS ids), for
    /// tests that place a synthetic machine.
    #[cfg(test)]
    pub(crate) fn root_on(&self, cpus: &[usize], bind: ProcBind, width: usize) -> Arc<Resolved> {
        self.root(Some(&MaskKey::from_cpus(cpus.iter().copied())), bind, width)
    }
}

#[cfg(test)]
mod tests;
