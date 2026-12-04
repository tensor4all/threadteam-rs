//! The per-participant place map of a region (v1 specification §3.3,
//! threadteam-rs#88 decision D6).
//!
//! The map is computed once, when a placement is resolved, from the places
//! ([`Places::resolve`]) and the participants' assignment ([`assign`]); reading
//! it afterwards is an index into a boxed slice and allocates nothing. No OS
//! CPU id appears in it: a node or a domain is an opaque key.

use std::sync::Arc;

use crate::places::{assign, Assignment, Partition, PlaceList, Policy};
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
    /// The NUMA node of the participant's place.
    pub node: NodeKey,
    /// The domain of the participant's place.
    pub domain: DomainKey,
    /// The participant's number among the region's participants in the same
    /// domain, `0..domain_width`, in participant order.
    pub domain_rank: usize,
    /// How many of the region's participants are in this domain.
    pub domain_width: usize,
}

/// The domain map of a region: each participant's [`ParticipantPlace`], and the
/// region's distinct domains in a fixed order.
///
/// Participant order is not constrained (D6): under `Spread` the members of one
/// domain may have non-adjacent participant indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainMap {
    places: Box<[ParticipantPlace]>,
    /// Distinct domains, ascending by key (the topology's order), the unknown
    /// domain last.
    domains: Box<[DomainKey]>,
    /// Per participant, its index into `domains`.
    index: Box<[usize]>,
    /// What the participants' children inherit; `None` for an unpinned map.
    region: Option<Region>,
}

/// The assignment behind a [`DomainMap`]: the places of nesting level `depth`
/// and, per participant, its place and the partition its children inherit
/// (`assign`'s result), read when a region forks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) depth: usize,
    pub(crate) list: Arc<PlaceList>,
    pub(crate) assigns: Box<[Assignment]>,
}

impl DomainMap {
    /// The number of participants.
    pub fn width(&self) -> usize {
        self.places.len()
    }

    /// The place of participant `p`; `None` when `p >= width()`. Allocates
    /// nothing.
    pub fn participant(&self, p: usize) -> Option<&ParticipantPlace> {
        self.places.get(p)
    }

    /// The distinct domains of the region, in a fixed order: the topology's
    /// order, with [`DomainKey::UNKNOWN`] last when some participant has no
    /// known domain.
    pub fn domains(&self) -> &[DomainKey] {
        &self.domains
    }

    /// The index of participant `p`'s domain in [`domains`](Self::domains);
    /// `None` when `p >= width()`. Allocates nothing.
    pub fn domain_index(&self, p: usize) -> Option<usize> {
        self.index.get(p).copied()
    }

    /// Every participant unplaced: one unknown domain.
    pub(crate) fn unknown(width: usize) -> Self {
        Self::from_keys(vec![(NodeKey::UNKNOWN, DomainKey::UNKNOWN); width])
    }

    /// The map of `width` participants assigned by `policy` over `list` (places
    /// of the CPU positions `mask`, ascending OS CPU ids), the whole list as
    /// the partition, the parent on place `parent`, at depth 0.
    #[cfg(test)]
    pub(crate) fn build(
        topology: &Topology,
        mask: &[usize],
        list: &PlaceList,
        policy: Policy,
        parent: usize,
        width: usize,
    ) -> Option<Self> {
        let part = list.full();
        Self::build_in(
            topology,
            mask,
            &Arc::new(list.clone()),
            0,
            policy,
            part,
            parent,
            width,
        )
    }

    /// The map of `width` participants assigned by `policy` inside `partition`
    /// of `list` (the places of nesting level `depth`), the parent on place
    /// `parent`. `None` when the assignment is undefined (no participant,
    /// `parent` outside the partition).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_in(
        topology: &Topology,
        mask: &[usize],
        list: &Arc<PlaceList>,
        depth: usize,
        policy: Policy,
        partition: Partition,
        parent: usize,
        width: usize,
    ) -> Option<Self> {
        if width == 0 {
            return None;
        }
        let assigns = (0..width)
            .map(|i| assign(policy, partition, parent, width, i))
            .collect::<Option<Vec<_>>>()?;
        let keys = assigns
            .iter()
            .map(|a| keys_of(topology, mask, list.place(a.place)))
            .collect();
        let mut map = Self::from_keys(keys);
        map.region = Some(Region {
            depth,
            list: Arc::clone(list),
            assigns: assigns.into(),
        });
        Some(map)
    }

    /// The assignment behind this map, for the children of a fork.
    pub(crate) fn region(&self) -> Option<&Region> {
        self.region.as_ref()
    }

    fn from_keys(keys: Vec<(NodeKey, DomainKey)>) -> Self {
        let mut domains: Vec<DomainKey> = keys.iter().map(|k| k.1).collect();
        domains.sort_by_key(|d| d.0);
        domains.dedup();
        let mut seen = vec![0usize; domains.len()];
        let index: Vec<usize> = keys
            .iter()
            .map(|k| domains.binary_search_by_key(&k.1 .0, |d| d.0).unwrap())
            .collect();
        for &i in &index {
            seen[i] += 1;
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
                    domain_width: seen[i],
                }
            })
            .collect();
        DomainMap {
            places,
            domains: domains.into(),
            index: index.into(),
            region: None,
        }
    }
}

/// The node and domain of a place: those of its lowest CPU (a place that
/// spans several, such as a socket, reports the first).
fn keys_of(topology: &Topology, mask: &[usize], place: &[usize]) -> (NodeKey, DomainKey) {
    let Some(&cpu) = place.first().and_then(|&pos| mask.get(pos)) else {
        return (NodeKey::UNKNOWN, DomainKey::UNKNOWN);
    };
    let node = topology
        .numa_domains()
        .iter()
        .position(|d| d.cpus().binary_search(&cpu).is_ok())
        .map_or(NodeKey::UNKNOWN, |i| NodeKey(i as u32));
    let domain = topology
        .cache_domains()
        .iter()
        .position(|d| d.cpus().binary_search(&cpu).is_ok())
        .map_or(DomainKey::UNKNOWN, |i| DomainKey(i as u32));
    (node, domain)
}

#[cfg(test)]
mod tests;
