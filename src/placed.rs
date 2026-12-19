//! Caller-owned, first-written byte mappings.

use crate::{NodeKey, TeamExec};

/// One consecutive share of the active Team.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedRequest {
    /// Positive width of the share, in participant order.
    pub participants: usize,
    /// Logical byte length; zero requests an unmapped idle share.
    pub bytes: usize,
}

/// Failure to allocate or first-write caller-owned placed storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlacementAllocError {
    /// Use a persistent Team instead of an ephemeral scope.
    UnavailableTeam,
    /// The backend cannot provide trustworthy anonymous pages.
    Unsupported,
    /// Zero width or a share exceeding the active region.
    InvalidShare { index: usize },
    /// The requests leave part of the active region uncovered.
    IncompleteCoverage { covered: usize, size: usize },
    /// A logical or rounded length exceeds the Rust slice limit.
    InvalidLength { index: usize },
    /// Checked arithmetic failed while processing this request.
    Overflow { index: usize },
    /// At least one participant has no known node.
    UnknownNode { index: usize },
    /// The share crosses nodes; split it into smaller requests.
    MixedNodes { index: usize },
    /// The total rounded charge exceeds the caller's limit.
    CapExceeded { required: usize, allowed: usize },
    /// The operating system could not supply the mapping.
    MappingFailed { index: usize },
    /// The writer's CPU could not be verified on its assigned node.
    WriterPlacement { participant: usize },
}

impl core::fmt::Display for PlacementAllocError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "placed allocation failed: {self:?}")
    }
}

impl std::error::Error for PlacementAllocError {}

/// Owned initialized bytes, independent of the Team and its workspace.
///
/// Nonempty buffers are page aligned. Moving a buffer does not migrate its
/// pages, and dropping it releases the entire mapping.
#[derive(Debug)]
pub struct PlacedBytes {
    node: NodeKey,
    #[cfg(target_os = "linux")]
    len: usize,
    #[cfg(target_os = "linux")]
    mapping: Mapping,
}

impl PlacedBytes {
    /// The initialized logical bytes (not the rounded padding).
    pub fn as_bytes(&self) -> &[u8] {
        #[cfg(target_os = "linux")]
        return &self.mapping.bytes()[..self.len];
        #[cfg(not(target_os = "linux"))]
        &[]
    }

    /// Exclusive access to the initialized logical bytes.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        #[cfg(target_os = "linux")]
        return &mut self.mapping.bytes_mut()[..self.len];
        #[cfg(not(target_os = "linux"))]
        &mut []
    }

    /// The rounded payload charge, zero for an idle share.
    pub fn mapped_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        return self.mapping.len;
        #[cfg(not(target_os = "linux"))]
        0
    }

    /// Intended writers' node in the original pool topology, not residency.
    pub fn node(&self) -> NodeKey {
        self.node
    }
}

impl TeamExec<'_> {
    /// Allocate zeroed buffers in request order and first-write their pages
    /// in one section on the current placement. Idle shares do not map pages.
    ///
    /// This does not use the workspace budget or enforce OS memory policy.
    /// The cap bounds rounded mapping lengths, not physical commitment.
    /// CPU verification samples each writer immediately before its stores;
    /// it neither prevents migration nor verifies residency.
    ///
    /// # Examples
    ///
    /// ```
    /// use threadteam::{PlacedBytes, PlacedRequest, PlacementAllocError, TeamExec};
    ///
    /// // Call with a placed persistent Team whose active region is on one node.
    /// fn table(team: &mut TeamExec<'_>) -> Result<PlacedBytes, PlacementAllocError> {
    ///     let request = PlacedRequest { participants: team.size().get(), bytes: 128 };
    ///     let mut buffers = team.allocate_placed(&[request], 64 * 1024)?;
    ///     let mut buffer = buffers.pop().expect("one result for one request");
    ///     buffer.as_bytes_mut()[0] = 42;
    ///     Ok(buffer)
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`PlacementAllocError`] for nonpersistent scopes, unsupported
    /// backends, invalid coverage, lengths or placement, excess rounded charge,
    /// OS mapping failure, or a writer not observed on its assigned node.
    pub fn allocate_placed(
        &mut self,
        requests: &[PlacedRequest],
        max_mapped_bytes: usize,
    ) -> Result<Vec<PlacedBytes>, PlacementAllocError> {
        if !self.has_workspace() {
            return Err(PlacementAllocError::UnavailableTeam);
        }
        #[cfg(target_os = "linux")]
        return allocate(self, requests, max_mapped_bytes);
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (requests, max_mapped_bytes);
            Err(PlacementAllocError::Unsupported)
        }
    }
}

#[cfg(target_os = "linux")]
use linux::*;

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::domain_map::ParticipantPlace;
    use crate::workspace::{os_alloc, os_free, round_up, trusted_page_size};
    use core::ptr::NonNull;
    use std::sync::Mutex;
    use PlacementAllocError::*;

    #[derive(Debug)]
    pub(super) struct Mapping {
        ptr: NonNull<u8>,
        pub(super) len: usize,
        #[cfg(test)]
        releases: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
    }

    // SAFETY: the mapping is uniquely owned, not thread-affine, and only
    // exposes mutation through an exclusive borrow. Drop runs once.
    unsafe impl Send for Mapping {}
    // SAFETY: shared access exposes immutable initialized bytes only.
    unsafe impl Sync for Mapping {}

    impl Mapping {
        fn new(len: usize) -> Option<Self> {
            let ptr = if len == 0 {
                NonNull::dangling()
            } else {
                os_alloc(len)?
            };
            Some(Self {
                ptr,
                len,
                #[cfg(test)]
                releases: None,
            })
        }

        pub(super) fn bytes(&self) -> &[u8] {
            // SAFETY: fresh private anonymous pages are initialized to zero;
            // the validated length fits isize, and the owner keeps them live.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }

        pub(super) fn bytes_mut(&mut self) -> &mut [u8] {
            // SAFETY: same address, initialized byte validity and lifetime as
            // bytes(), with exclusive access through the unique owner.
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            if self.len != 0 {
                // SAFETY: this uniquely owned pointer came from os_alloc with
                // this exact length; all borrows ended before drop.
                unsafe { os_free(self.ptr, self.len) };
                #[cfg(test)]
                if let Some(count) = &self.releases {
                    count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
    }

    fn plan(
        places: &[ParticipantPlace],
        requests: &[PlacedRequest],
        page: usize,
        cap: usize,
    ) -> Result<Vec<(NodeKey, usize)>, PlacementAllocError> {
        let mut plan = Vec::with_capacity(requests.len().min(places.len()));
        let mut covered = 0usize;
        let mut required = 0usize;
        for (index, req) in requests.iter().enumerate() {
            let end = covered
                .checked_add(req.participants)
                .ok_or(Overflow { index })?;
            if end == covered || end > places.len() {
                return Err(InvalidShare { index });
            }
            let mut mixed = false;
            let node = places[covered].node;
            for place in &places[covered..end] {
                if place.node == NodeKey::UNKNOWN {
                    return Err(UnknownNode { index });
                }
                mixed |= place.node != node;
            }
            if mixed {
                return Err(MixedNodes { index });
            }
            if req.bytes > isize::MAX as usize {
                return Err(InvalidLength { index });
            }
            let rounded = round_up(req.bytes, page).ok_or(Overflow { index })?;
            if rounded > isize::MAX as usize {
                return Err(InvalidLength { index });
            }
            required = required.checked_add(rounded).ok_or(Overflow { index })?;
            plan.push((node, rounded));
            covered = end;
        }
        if covered != places.len() {
            return Err(IncompleteCoverage {
                covered,
                size: places.len(),
            });
        }
        if required > cap {
            return Err(CapExceeded {
                required,
                allowed: cap,
            });
        }
        Ok(plan)
    }

    pub(super) fn allocate(
        team: &mut TeamExec<'_>,
        requests: &[PlacedRequest],
        cap: usize,
    ) -> Result<Vec<PlacedBytes>, PlacementAllocError> {
        let page = trusted_page_size().ok_or(Unsupported)?;
        allocate_with(
            team,
            requests,
            page,
            cap,
            Mapping::new,
            |_, expected, actual, chunk| {
                if expected != actual {
                    return false;
                }
                for bytes in chunk.chunks_exact_mut(page) {
                    // SAFETY: the first byte exists and belongs exclusively to
                    // this writer. Volatile forces a store even on zero backing.
                    unsafe { core::ptr::write_volatile(&mut bytes[0], 0) };
                }
                true
            },
        )
    }

    #[cfg(test)]
    mod tests;

    fn allocate_with(
        team: &mut TeamExec<'_>,
        requests: &[PlacedRequest],
        page: usize,
        cap: usize,
        mut map: impl FnMut(usize) -> Option<Mapping>,
        write: impl Fn(usize, NodeKey, NodeKey, &mut [u8]) -> bool + Sync,
    ) -> Result<Vec<PlacedBytes>, PlacementAllocError> {
        let plan = plan(team.places(), requests, page, cap)?;
        let mut result = Vec::with_capacity(plan.len());
        for (index, (req, (node, len))) in requests.iter().zip(plan).enumerate() {
            let mapping =
                if len == 0 { Mapping::new(0) } else { map(len) }.ok_or(MappingFailed { index })?;
            result.push(PlacedBytes {
                node,
                len: req.bytes,
                mapping,
            });
        }
        if result.iter().all(|buf| buf.mapping.len == 0) {
            return Ok(result);
        }

        let mut chunks = Vec::with_capacity(team.size().get());
        for (req, buf) in requests.iter().zip(&mut result) {
            let mut rest = buf.mapping.bytes_mut();
            let pages = rest.len() / page;
            for rank in 0..req.participants {
                let count = pages / req.participants + usize::from(rank < pages % req.participants);
                let (chunk, tail) = rest.split_at_mut(count * page);
                chunks.push(Mutex::new((buf.node, chunk, true)));
                rest = tail;
            }
        }
        let locator = team.node_locator();
        team.reborrow().run_with(|p| {
            let mut state = chunks[p.index()].lock().unwrap();
            let (node, chunk, ok) = &mut *state;
            if !chunk.is_empty() {
                // SAFETY: sched_getcpu has no preconditions.
                let cpu = unsafe { libc::sched_getcpu() };
                let actual = usize::try_from(cpu).map_or(NodeKey::UNKNOWN, &locator);
                *ok = write(p.index(), *node, actual, chunk);
            }
        });
        for (participant, state) in chunks.into_iter().enumerate() {
            if !state.into_inner().unwrap().2 {
                return Err(WriterPlacement { participant });
            }
        }
        Ok(result)
    }
}
