//! The team workspace: per-member scratch slots and per-domain panels that
//! follow placement (threadteam-rs#103, v1 specification §4).
//!
//! A [`Team`](crate::Team) owns one [`WorkspaceStore`]. Its entries are grow-only
//! buffers of **fresh OS pages** (`mmap` on Linux and macOS, page-aligned
//! `std::alloc` elsewhere), so that the first write decides the page's node. An
//! entry is grown by the participant that uses it, on its own thread and after
//! its pin, in the grow phase that opens the first section of a reservation
//! whose entries are too small. threadteam never initialises an entry.
//!
//! # Keys
//!
//! * A **slot** is keyed by `(depth, participant, node)`: the participant is
//!   identified by the pool slot of its worker (`1 + slot`; `0` for the leader
//!   of the root token) and `node` is the node its placement reports now. A
//!   participant re-pinned to another node therefore takes another entry, on
//!   the new node's pages. The pages of the old one stay retained until the
//!   cap needs them (idle entries are cleared first).
//! * A **panel** is keyed by `(depth, leader of the region, domain)`.
//! * `depth` counts the live reservations above a region
//!   ([`WorkspaceReservation::split`]): a nested reservation's entries are
//!   disjoint from every live entry of its ancestors, and two concurrent
//!   children never share an entry because their participants and leaders
//!   differ.

use crate::domain_map::{DomainKey, NodeKey, ParticipantPlace};
use crate::sync::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use crate::team::{Participant, TeamExec};
use core::alloc::Layout;
use core::fmt;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::NonNull;
use std::sync::{Mutex, OnceLock, PoisonError};

/// The floor of the default cap: 100 MiB.
pub(crate) const CAP_FLOOR: usize = 100 << 20;

/// Nesting levels of live reservations a team supports.
const MAX_DEPTH: usize = 8;

/// The OS page size.
pub(crate) fn page_size() -> usize {
    static PAGE: OnceLock<usize> = OnceLock::new();
    *PAGE.get_or_init(|| {
        #[cfg(any(target_os = "linux", target_vendor = "apple"))]
        return trusted_page_size().unwrap_or(4096);
        #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
        4096
    })
}

/// OS page size without a guessed fallback.
#[cfg(any(target_os = "linux", target_vendor = "apple"))]
pub(crate) fn trusted_page_size() -> Option<usize> {
    static PAGE: OnceLock<Option<usize>> = OnceLock::new();
    *PAGE.get_or_init(|| {
        // SAFETY: sysconf has no preconditions.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(size).ok().filter(|&size| size > 0)
    })
}

/// `bytes` fresh pages from the OS (`bytes` a multiple of the page size).
pub(crate) fn os_alloc(bytes: usize) -> Option<NonNull<u8>> {
    if bytes == 0 {
        return None;
    }
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    {
        // SAFETY: an anonymous private mapping with no address hint.
        let p = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            None
        } else {
            NonNull::new(p.cast())
        }
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    {
        let layout = Layout::from_size_align(bytes, page_size()).ok()?;
        // SAFETY: `bytes` is non-zero (checked at the top of the function).
        NonNull::new(unsafe { std::alloc::alloc(layout) })
    }
}

/// Gives back what [`os_alloc`] returned for the same `bytes`.
///
/// # Safety
///
/// `ptr` came from `os_alloc(bytes)` and is not used afterwards.
pub(crate) unsafe fn os_free(ptr: NonNull<u8>, bytes: usize) {
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    {
        libc::munmap(ptr.as_ptr().cast(), bytes);
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    {
        if let Ok(layout) = Layout::from_size_align(bytes, page_size()) {
            std::alloc::dealloc(ptr.as_ptr(), layout);
        }
    }
}

pub(crate) fn round_up(n: usize, to: usize) -> Option<usize> {
    n.checked_add(to - 1).map(|v| v / to * to)
}

/// What a consumer asks of the workspace for one invocation (§4.2).
///
/// # Examples
///
/// ```
/// use core::alloc::Layout;
/// use threadteam::WorkspaceReq;
/// let req = WorkspaceReq {
///     per_member: Layout::from_size_align(1 << 20, 64).unwrap(),
///     per_domain: None,
/// };
/// assert!(req.per_domain.is_none());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceReq {
    /// Scratch of **each** participant (size and alignment); not zero-sized.
    pub per_member: Layout,
    /// The storage of **one** domain, whatever its width (the consumer sizes
    /// it for the largest domain width of the region); `None` for no panel.
    pub per_domain: Option<Layout>,
}

/// Why a reservation or a section of one was refused. Every error is returned
/// before any consumer code runs, so the consumer's output is untouched.
///
/// # Examples
///
/// ```
/// use threadteam::WorkspaceError;
/// let e = WorkspaceError::ExceedsCap { configured: 1, retained: 0, required: 2 };
/// assert!(e.to_string().contains("cap"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum WorkspaceError {
    /// The token has no team workspace (a plain [`Pool`](crate::Pool) token,
    /// or a serial one): the caller keeps its own storage. A caller never
    /// switches routes after a failure of another kind.
    #[error("this token has no team workspace; the caller keeps its own storage")]
    NoWorkspace,
    /// The reservation needs more than the cap, also after clearing every idle
    /// entry.
    #[error(
        "the workspace needs {required} bytes, over the cap of {configured} bytes \
         ({retained} bytes are retained; live reservations may also have pending growth)"
    )]
    ExceedsCap {
        /// The effective cap.
        configured: usize,
        /// Bytes actually retained (mapped pages) at the refusal. Admission
        /// also counts pending growth of live reservations.
        retained: usize,
        /// Bytes the reservation needs in total (entries rounded to pages).
        required: usize,
    },
    /// The OS refused the pages of an entry.
    #[error("the OS refused {bytes} bytes of workspace pages")]
    Alloc {
        /// The size of the first refused entry (page-rounded): the slot's or
        /// the panel's, whichever participant recorded its refusal first.
        bytes: usize,
    },
    /// Zero size, an alignment above the page size, a nesting too deep, or an
    /// entry already held.
    #[error("invalid workspace request: {0}")]
    InvalidRequest(&'static str),
}

/// What a [`Team`](crate::Team) retains of its workspace.
///
/// # Examples
///
/// ```
/// let pool = threadteam::Pool::builder().threads(1).build()?;
/// let team = pool.into_team(1).expect("an idle pool");
/// let s = team.workspace_stats();
/// assert_eq!((s.entries, s.retained_bytes), (0, 0));
/// assert!(s.limit >= 100 << 20);
/// # Ok::<(), threadteam::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceStats {
    /// Entries holding pages.
    pub entries: usize,
    /// Bytes of those pages (page-rounded).
    pub retained_bytes: usize,
    /// The effective cap.
    pub limit: usize,
}

/// One grow-only buffer of OS pages.
struct Entry {
    ptr: AtomicPtr<u8>,
    bytes: AtomicUsize,
    /// Held by a live reservation: not cleared, not given to another.
    busy: AtomicBool,
    /// Growth promised to the live reservation that holds this entry and not
    /// yet grown; zero when idle or grown.
    pending: AtomicUsize,
}

impl Entry {
    fn new() -> Entry {
        Entry {
            ptr: AtomicPtr::new(core::ptr::null_mut()),
            bytes: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
            pending: AtomicUsize::new(0),
        }
    }

    fn bytes(&self) -> usize {
        self.bytes.load(Ordering::Acquire)
    }

    fn busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    /// Grows to at least `need` bytes with fresh pages, on the calling thread.
    /// The new pages are installed first and the old ones (uninitialised
    /// scratch) given back after, so `bytes` is the mapped length of `ptr` (or
    /// both are zero) at every point.
    ///
    /// Only the one owner of a held (`busy`) entry calls this. `free_idle`
    /// skips held entries and runs only under `&mut Team` (`set_limit`,
    /// `clear_workspace`, drop) or in `acquire` under the store lock, where the
    /// caller's own entries are already claimed; an idle entry is never grown.
    fn grow(&self, need: usize, store: &WorkspaceStore) -> Result<(), usize> {
        let old = self.bytes();
        if old >= need {
            debug_assert_eq!(self.pending.load(Ordering::Acquire), 0);
            return Ok(());
        }
        if store.inject_failure() {
            return Err(need);
        }
        let Some(new) = os_alloc(need) else {
            return Err(need);
        };
        let prev = NonNull::new(self.ptr.swap(new.as_ptr(), Ordering::AcqRel));
        self.bytes.store(need, Ordering::Release);
        if let Some(prev) = prev {
            // SAFETY: `prev` was mapped for `old` bytes by an earlier grow of
            // this entry, which only its one owner (this participant) calls;
            // the entry now names `new`, so nothing refers to `prev`.
            unsafe { os_free(prev, old) };
        }
        let growth = need - old;
        // The growth was committed at acquire: move it from pending to
        // retained; `committed` (their sum) is unchanged.
        debug_assert_eq!(self.pending.load(Ordering::Acquire), growth);
        self.pending.swap(0, Ordering::AcqRel);
        store.retained.fetch_add(growth, Ordering::AcqRel);
        if old == 0 {
            store.entries.fetch_add(1, Ordering::AcqRel);
        }
        #[cfg(test)]
        store
            .grown
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((std::thread::current().id(), new.as_ptr() as usize));
        Ok(())
    }

    /// Gives the pages back (an idle entry only).
    fn free(&self, store: &WorkspaceStore) {
        let bytes = self.bytes.swap(0, Ordering::AcqRel);
        if let Some(p) = NonNull::new(self.ptr.swap(core::ptr::null_mut(), Ordering::AcqRel)) {
            // SAFETY: mapped for `bytes` bytes by `grow`; nobody holds it (idle
            // or freed by its own reservation before any pending was recorded).
            debug_assert_eq!(self.pending.load(Ordering::Acquire), 0);
            unsafe { os_free(p, bytes) };
            store.retained.fetch_sub(bytes, Ordering::AcqRel);
            store.committed.fetch_sub(bytes, Ordering::AcqRel);
            store.entries.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        let bytes = self.bytes.load(Ordering::Acquire);
        if let Some(p) = NonNull::new(self.ptr.load(Ordering::Acquire)) {
            // SAFETY: as `free`; `&mut self` makes this the only user.
            unsafe { os_free(p, bytes) };
        }
    }
}

/// The entries of one nesting depth.
struct Level {
    slots: Box<[Entry]>,
    panels: Box<[Entry]>,
}

/// A team's workspace: the entries, the cap and the counters.
pub(crate) struct WorkspaceStore {
    uids: usize,
    /// Node keys plus one for `Unknown`.
    nodes: usize,
    /// Domain keys plus one for `Unknown`.
    domains: usize,
    levels: [OnceLock<Level>; MAX_DEPTH],
    /// Actual mapped bytes (the `retained_bytes` statistic).
    retained: AtomicUsize,
    /// `retained` plus pending growth committed to live reservations. On
    /// concurrent paths (`acquire`, cold `Drop`, and `free_idle` from
    /// `acquire`) changes are serialised by `lock`; `grow` moves bytes from
    /// pending to retained without changing their sum, and `clear`/`set_limit`
    /// run under `&mut self`.
    committed: AtomicUsize,
    entries: AtomicUsize,
    /// The topology-derived cap ([`default_limit`]).
    default_limit: AtomicUsize,
    /// The width of the team ([`Pool::into_team`](crate::Pool::into_team)).
    team_width: AtomicUsize,
    /// `PoolBuilder::workspace_limit` / `Team::set_workspace_limit`.
    limit_override: Option<usize>,
    /// Serialises reservations' accounting (cold and warm: it is brief).
    lock: Mutex<()>,
    /// Test support: the number of OS allocations still allowed (`usize::MAX`
    /// off); the one after it fails.
    allow_allocs: AtomicUsize,
    #[cfg(test)]
    grown: Mutex<Vec<(std::thread::ThreadId, usize)>>,
}

impl WorkspaceStore {
    pub(crate) fn new(
        workers: usize,
        topology: &crate::Topology,
        limit_override: Option<usize>,
    ) -> WorkspaceStore {
        Self::with_shape(
            workers,
            topology.node_count(),
            topology.domain_count(),
            limit_override,
        )
    }

    fn with_shape(
        workers: usize,
        nodes: usize,
        domains: usize,
        limit_override: Option<usize>,
    ) -> WorkspaceStore {
        WorkspaceStore {
            uids: workers + 1,
            nodes: nodes + 1,
            domains: domains + 1,
            levels: [const { OnceLock::new() }; MAX_DEPTH],
            retained: AtomicUsize::new(0),
            committed: AtomicUsize::new(0),
            entries: AtomicUsize::new(0),
            default_limit: AtomicUsize::new(CAP_FLOOR),
            team_width: AtomicUsize::new(workers.max(1)),
            limit_override,
            lock: Mutex::new(()),
            allow_allocs: AtomicUsize::new(usize::MAX),
            #[cfg(test)]
            grown: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn set_default_limit(&self, bytes: usize) {
        self.default_limit.store(bytes, Ordering::Relaxed);
    }

    pub(crate) fn set_team_width(&self, width: usize) {
        self.team_width.store(width.max(1), Ordering::Relaxed);
    }

    /// The cap over the team's width, rounded down to pages: entries are page-rounded.
    pub(crate) fn member_limit(&self) -> usize {
        let share = self.limit() / self.team_width.load(Ordering::Relaxed);
        share - share % page_size()
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit_override
            .unwrap_or_else(|| self.default_limit.load(Ordering::Relaxed))
    }

    pub(crate) fn stats(&self) -> WorkspaceStats {
        WorkspaceStats {
            entries: self.entries.load(Ordering::Acquire),
            retained_bytes: self.retained.load(Ordering::Acquire),
            limit: self.limit(),
        }
    }

    /// Sets the cap; a cap below the retained bytes first clears the idle
    /// entries (the caller holds `&mut Team`, so every entry is idle).
    pub(crate) fn set_limit(&mut self, bytes: usize) {
        self.limit_override = Some(bytes);
        if self.retained.load(Ordering::Acquire) > bytes {
            self.clear();
        }
    }

    /// Frees every idle entry.
    pub(crate) fn clear(&self) {
        // `Team::clear_workspace` takes `&mut Team`: every entry is idle.
        self.free_idle();
    }

    /// Records `pending` growth promised for `e` (under `self.lock`; `e` is
    /// idle, so its previous pending is zero).
    fn commit_pending(&self, e: &Entry, pending: usize) {
        debug_assert_eq!(e.pending.load(Ordering::Acquire), 0);
        e.pending.store(pending, Ordering::Release);
        if pending != 0 {
            self.committed.fetch_add(pending, Ordering::AcqRel);
        }
    }

    /// Releases the growth still promised for `e` (under `self.lock`, when a
    /// reservation drops or fails before growing every entry).
    fn release_pending(&self, e: &Entry) {
        let pending = e.pending.swap(0, Ordering::AcqRel);
        if pending != 0 {
            self.committed.fetch_sub(pending, Ordering::AcqRel);
        }
    }

    /// Frees every entry no live reservation holds. Callers: `clear`/`set_limit`
    /// (`&mut Team` or `&mut self`: no reservation can exist, so pending is
    /// zero and `committed == retained`), and `acquire` under `self.lock` after
    /// it has claimed its own entries. A reservation claims (`busy`) its
    /// entries under that same lock before any grow, and only a claimed entry
    /// is grown, so an idle entry is never racing a grow.
    fn free_idle(&self) {
        for level in self.levels.iter().filter_map(OnceLock::get) {
            for e in level.slots.iter().chain(level.panels.iter()) {
                if !e.busy() {
                    e.free(self);
                }
            }
        }
    }

    /// Test support: fail the OS allocation after `n` more successful ones.
    #[cfg(any(test, loom, feature = "test-hooks"))]
    pub(crate) fn fail_after(&self, n: Option<usize>) {
        self.allow_allocs
            .store(n.unwrap_or(usize::MAX), Ordering::SeqCst);
    }

    fn inject_failure(&self) -> bool {
        let mut n = self.allow_allocs.load(Ordering::SeqCst);
        loop {
            match n {
                usize::MAX => return false,
                0 => return true,
                _ => match self.allow_allocs.compare_exchange(
                    n,
                    n - 1,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => return false,
                    Err(now) => n = now,
                },
            }
        }
    }

    fn level(&self, depth: usize) -> Option<&Level> {
        let cell = self.levels.get(depth)?;
        Some(cell.get_or_init(|| {
            Level {
                slots: (0..self.uids * self.nodes).map(|_| Entry::new()).collect(),
                panels: (0..self.uids * self.domains)
                    .map(|_| Entry::new())
                    .collect(),
            }
        }))
    }

    fn slot<'a>(&self, level: &'a Level, uid: usize, node: NodeKey) -> &'a Entry {
        let n = node.index().filter(|&i| i + 1 < self.nodes);
        &level.slots[uid.min(self.uids - 1) * self.nodes + n.unwrap_or(self.nodes - 1)]
    }

    fn panel<'a>(&self, level: &'a Level, lead: usize, domain: DomainKey) -> &'a Entry {
        let d = domain.index().filter(|&i| i + 1 < self.domains);
        &level.panels[lead.min(self.uids - 1) * self.domains + d.unwrap_or(self.domains - 1)]
    }
}

impl fmt::Debug for WorkspaceStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkspaceStore")
            .field("stats", &self.stats())
            .finish()
    }
}

/// The default cap (D9): the larger of 100 MiB and
/// `2 × Σ L3 of the team's domains + 2 × width × L2`.
///
/// `domains` are the domain indices of the team's placement (none is counted
/// for an unknown domain); an unknown cache size counts as zero.
pub(crate) fn default_limit(
    topology: &crate::Topology,
    domains: &[DomainKey],
    width: usize,
) -> usize {
    let l3: usize = domains
        .iter()
        .filter_map(|d| d.index())
        .fold(0usize, |a, i| {
            a.saturating_add(topology.domain_llc_bytes(i))
        });
    let l2 = topology.max_l2_bytes();
    let want = l3
        .saturating_mul(2)
        .saturating_add(width.saturating_mul(l2).saturating_mul(2));
    want.max(CAP_FLOOR)
}

/// A team token's handle on its workspace, carried by [`TeamExec`] and the
/// token it came from.
#[derive(Clone, Copy)]
pub(crate) struct WsCtx<'a> {
    pub(crate) store: &'a WorkspaceStore,
    /// The unique id of the region's leader (`0` the root leader, `1 + slot`).
    pub(crate) lead_uid: usize,
    /// The number of live reservations above this region.
    pub(crate) depth: usize,
}

/// Where a region's participants take their entries from.
struct Geometry<'a> {
    store: &'a WorkspaceStore,
    level: &'a Level,
    places: &'a [ParticipantPlace],
    ids: &'a [usize],
    lead_uid: usize,
}

impl Geometry<'_> {
    fn uid(&self, p: usize) -> usize {
        match p.checked_sub(1) {
            None => self.lead_uid,
            Some(k) => self.ids[k] + 1,
        }
    }

    fn slot(&self, p: usize) -> &Entry {
        self.store
            .slot(self.level, self.uid(p), self.places[p].node)
    }

    fn panel(&self, p: usize) -> &Entry {
        self.store
            .panel(self.level, self.lead_uid, self.places[p].domain)
    }

    /// Every entry the region borrows, with the bytes it needs: a slot per
    /// participant, a panel per domain (at its rank-0 participant).
    fn each(&self, member: usize, domain: Option<usize>, mut f: impl FnMut(&Entry, usize)) {
        for p in 0..self.places.len() {
            f(self.slot(p), member);
            if let (Some(d), 0) = (domain, self.places[p].domain_rank) {
                f(self.panel(p), d);
            }
        }
    }
}

/// What one participant takes part with: its slot and, when the request has a
/// panel, its domain's entry (`grows_panel`: this participant is the one that
/// grows it).
struct Mine<'e> {
    slot: &'e Entry,
    /// Page-rounded slot bytes.
    member: usize,
    /// The slot bytes the consumer asked for.
    member_size: usize,
    /// The domain's panel entry and its page-rounded bytes.
    panel: Option<(&'e Entry, usize)>,
    grows_panel: bool,
}

/// Keeps the first refused size.
fn record_failure(failed: &AtomicUsize, bytes: usize) {
    let _ = failed.compare_exchange(0, bytes, Ordering::SeqCst, Ordering::SeqCst);
}

/// One participant's side of a section of a reservation: the grow phase (when
/// `grow`), then the guarantee the consumer's view rests on, **per entry**:
/// the slot holds at least `member_size` bytes and, when a panel was
/// requested, the domain's entry is non-null with at least its rounded size.
/// Returns `None`, with the refused size recorded in `failed`, when the grow
/// phase failed anywhere, the barrier was cancelled, or an entry does not
/// meet the guarantee: the consumer then runs nowhere.
///
/// `barrier` is the one barrier that closes the grow phase (`false`: cancelled).
fn participant_view<'a>(
    store: &WorkspaceStore,
    mine: &Mine<'_>,
    grow: bool,
    failed: &AtomicUsize,
    barrier: impl FnOnce() -> bool,
) -> Option<(&'a mut [MaybeUninit<u8>], DomainPanel<'a>)> {
    if grow {
        if mine.slot.grow(mine.member, store).is_err() {
            record_failure(failed, mine.member);
        }
        if let (Some((e, d)), true) = (mine.panel, mine.grows_panel) {
            if e.grow(d, store).is_err() {
                record_failure(failed, d);
            }
        }
        if !barrier() || failed.load(Ordering::SeqCst) != 0 {
            return None;
        }
    }
    let ptr = mine.slot.ptr.load(Ordering::Acquire);
    if ptr.is_null() || mine.slot.bytes() < mine.member_size {
        record_failure(failed, mine.member);
        return None;
    }
    let panel = match mine.panel {
        Some((e, d)) => {
            let ptr = e.ptr.load(Ordering::Acquire);
            let len = e.bytes();
            if ptr.is_null() || len < d {
                record_failure(failed, d);
                return None;
            }
            DomainPanel {
                ptr,
                len,
                _borrow: PhantomData,
            }
        }
        None => DomainPanel {
            ptr: NonNull::dangling().as_ptr(),
            len: 0,
            _borrow: PhantomData,
        },
    };
    // SAFETY: the slot is held by this reservation (busy) for exactly this
    // participant, is non-null and at least `member_size` bytes (checked just
    // above, per entry) and is never handed to another participant or
    // reservation meanwhile.
    let scratch =
        unsafe { core::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), mine.member_size) };
    Some((scratch, panel))
}

/// Model-checking hook (`--cfg loom`): the real grow handshake of
/// [`WorkspaceReservation::run_with`] (`participant_view`: `Entry::grow`, the
/// failure record, the early return, the per-entry check) on the real
/// entries, with the caller supplying the barrier. Two participants share one
/// domain; participant 0 grows the panel. Admission (`acquire`, which records
/// pending growth) is outside this model, so these entries start with
/// `pending == 0`.
#[cfg(loom)]
#[doc(hidden)]
pub struct GrowModel {
    store: WorkspaceStore,
    failed: AtomicUsize,
    member: usize,
    domain: usize,
}

#[cfg(loom)]
impl GrowModel {
    /// A model of a cold reservation of `member` and `domain` bytes (page
    /// multiples); the entries are held, as `reserve` leaves them.
    pub fn new(member: usize, domain: usize) -> GrowModel {
        let m = GrowModel {
            store: WorkspaceStore::with_shape(2, 1, 1, None),
            failed: AtomicUsize::new(0),
            member,
            domain,
        };
        m.mine(0, |_| ());
        m.mine(1, |_| ());
        let level = m.store.level(0).expect("depth 0");
        for me in 0..2 {
            let slot = m.store.slot(level, me, NodeKey::from_index(0));
            m.store.commit_pending(slot, member);
        }
        let panel = m.store.panel(level, 0, DomainKey::from_index(0));
        m.store.commit_pending(panel, domain);
        m
    }

    fn entries(&self, me: usize) -> (&Entry, &Entry) {
        let level = self.store.level(0).expect("depth 0");
        let slot = self.store.slot(level, me, NodeKey::from_index(0));
        let panel = self.store.panel(level, 0, DomainKey::from_index(0));
        (slot, panel)
    }

    fn mine<R>(&self, me: usize, f: impl FnOnce(&Mine<'_>) -> R) -> R {
        let (slot, panel) = self.entries(me);
        slot.busy.store(true, Ordering::Release);
        panel.busy.store(true, Ordering::Release);
        f(&Mine {
            slot,
            member: self.member,
            member_size: self.member,
            panel: Some((panel, self.domain)),
            grows_panel: me == 0,
        })
    }

    /// Fail the next OS allocation (the next entry to grow is refused).
    pub fn refuse_next_alloc(&self) {
        self.store.fail_after(Some(0));
    }

    /// One participant's section: the grow phase closed by `barrier`, then the
    /// consumer's view. `Some((scratch bytes, panel bytes))` when the consumer
    /// would run, `None` when it would not. Writes the first byte of the
    /// scratch, as a consumer does.
    pub fn section(&self, me: usize, barrier: impl FnOnce() -> bool) -> Option<(usize, usize)> {
        let (slot, panel) = self.entries(me);
        let mine = Mine {
            slot,
            member: self.member,
            member_size: self.member,
            panel: Some((panel, self.domain)),
            grows_panel: me == 0,
        };
        let (scratch, panel) = participant_view(&self.store, &mine, true, &self.failed, barrier)?;
        scratch[0].write(1);
        Some((scratch.len(), panel.len()))
    }

    /// The refused size recorded by the sections so far (`0`: none).
    pub fn failed(&self) -> usize {
        self.failed.load(Ordering::SeqCst)
    }
}

/// A raw region of one domain's storage, shared by every member of the domain
/// (§4.3, D7).
///
/// The handle is `Copy` and `Sync`: threadteam never synchronises access to
/// the region. The consumer coordinates its writes and reads (flags kept in the
/// panel itself, a [`Participant::barrier`]); the one `unsafe` contract is that
/// its accesses do not race.
///
/// # Examples
///
/// ```
/// use core::alloc::Layout;
/// use threadteam::{Pool, WorkspaceReq};
/// let pool = Pool::builder().threads(1).build()?;
/// let team = pool.into_team(1).expect("an idle pool");
/// let req = WorkspaceReq {
///     per_member: Layout::new::<u64>(),
///     per_domain: Some(Layout::from_size_align(4096, 64).unwrap()),
/// };
/// team.exec(1).team(|mut t| {
///     t.reserve(&req).unwrap().run_with(|_p, ws| {
///         let panel = ws.domain_panel();
///         assert!(panel.len() >= 4096);
///         assert_eq!(panel.as_ptr() as usize % 64, 0);
///     }).unwrap();
/// }).unwrap();
/// # Ok::<(), threadteam::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct DomainPanel<'a> {
    ptr: *mut u8,
    len: usize,
    _borrow: PhantomData<&'a ()>,
}

// SAFETY: the handle is a raw region; sharing it shares no Rust reference. The
// consumer promises that its accesses do not race (type documentation).
unsafe impl Sync for DomainPanel<'_> {}
// SAFETY: as above.
unsafe impl Send for DomainPanel<'_> {}

impl DomainPanel<'_> {
    /// The start of the region: page-aligned, uninitialised. When the request
    /// had a `per_domain` layout it is non-null and valid for
    /// [`len`](Self::len) bytes in every section of a reservation, grown or
    /// warm (a section that could not guarantee that returns an error before
    /// the consumer runs). Dangling, and `len` zero, only when the request
    /// had no panel.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// The bytes of the region: at least the request's `per_domain.size()`
    /// whenever it had a panel (also on a warm section), zero when it had none.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the region is empty (no panel was requested).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl fmt::Debug for DomainPanel<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DomainPanel")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

/// What one participant borrows inside a reserved section: its own scratch,
/// its place and its domain's panel. Valid only inside the section closure.
pub struct Workspace<'a> {
    scratch: &'a mut [MaybeUninit<u8>],
    place: ParticipantPlace,
    panel: DomainPanel<'a>,
}

impl<'a> Workspace<'a> {
    /// This participant's slot: exclusive, uninitialised, page-aligned and
    /// exactly `per_member.size()` bytes long. Disjoint from every other
    /// participant's, and from every live entry of an ancestor reservation.
    pub fn member_scratch(&mut self) -> &mut [MaybeUninit<u8>] {
        self.scratch
    }

    /// Where this participant sits (§3.3).
    pub fn place(&self) -> ParticipantPlace {
        self.place
    }

    /// The panel of this participant's domain; every member of the domain
    /// receives the same region.
    pub fn domain_panel(&self) -> DomainPanel<'a> {
        self.panel
    }
}

impl fmt::Debug for Workspace<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("scratch_len", &self.scratch.len())
            .field("place", &self.place)
            .finish_non_exhaustive()
    }
}

/// A checked request over a region's entries (§4.3): hold it to run sections
/// that borrow the workspace. Dropping it releases the entries; their pages
/// stay with the team for the next reservation.
///
/// Made by [`TeamExec::reserve`].
#[must_use = "a reservation does nothing until a section runs on it"]
pub struct WorkspaceReservation<'a> {
    team: TeamExec<'a>,
    ws: WsCtx<'a>,
    /// Page-rounded bytes per slot and per panel.
    member: usize,
    domain: Option<usize>,
    /// The sizes the consumer asked for.
    member_size: usize,
    /// Some entry is smaller than needed: the next section grows first.
    grow: bool,
}

impl<'a> WorkspaceReservation<'a> {
    fn geometry<'g>(
        ws: &'g WsCtx<'_>,
        ids: &'g [usize],
        map: &'g crate::domain_map::Resolved,
    ) -> Option<Geometry<'g>> {
        Some(Geometry {
            store: ws.store,
            level: ws.store.level(ws.depth)?,
            places: map.places(),
            ids,
            lead_uid: ws.lead_uid,
        })
    }

    /// Grows every entry this reservation needs, only if some entry is too
    /// small.
    ///
    /// A cold reservation runs the same grow phase that opens the first
    /// [`run_with`](Self::run_with) section: every participant grows its own
    /// slot on its own thread, the participant with `domain_rank == 0` grows
    /// the domain's panel, and one barrier closes the phase. On a warm
    /// reservation this allocates nothing and dispatches nothing; once the
    /// entries hold the bound, later `ensure` calls are no-ops and the next
    /// `run_with` does not grow.
    ///
    /// # Errors
    ///
    /// [`WorkspaceError::Alloc`], with the first refused entry's size, before
    /// any consumer code runs. A failed `ensure` leaves the reservation cold:
    /// a later call grows only the entries still too small.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::alloc::Layout;
    /// use threadteam::{Pool, WorkspaceReq};
    /// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let team = pool.into_team(2).expect("an idle pool");
    /// let req = WorkspaceReq { per_member: Layout::from_size_align(1 << 16, 64).unwrap(), per_domain: None };
    /// team.exec(2).team(|mut t| {
    ///     let mut r = t.reserve(&req).unwrap();
    ///     r.ensure().unwrap();
    ///     r.run_with(|_p, ws| {
    ///         assert_eq!(ws.member_scratch().len(), 1 << 16);
    ///     }).unwrap();
    ///     r.ensure().unwrap(); // already large enough: no-op
    /// }).unwrap();
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn ensure(&mut self) -> Result<(), WorkspaceError> {
        if !self.grow {
            return Ok(());
        }
        self.run_with(|_, _| {})
    }

    /// Runs `f` on every participant at once, after the grow phase when an
    /// entry is too small.
    ///
    /// The grow phase (cold call only) is part of the section: every
    /// participant grows its own slot on its own thread, the participant with
    /// `domain_rank == 0` grows the domain's panel, and one barrier closes the
    /// phase. If the OS refuses any entry, no participant runs `f` and the
    /// call returns [`WorkspaceError::Alloc`]: the consumer's output is
    /// untouched. A warm call allocates nothing and dispatches nothing extra.
    ///
    /// # Errors
    ///
    /// [`WorkspaceError::Alloc`], before `f` runs anywhere.
    ///
    /// # Panics
    ///
    /// Re-raises the panic of any participant, as [`TeamExec::run_with`].
    ///
    /// # Examples
    ///
    /// ```
    /// use core::alloc::Layout;
    /// use threadteam::{Pool, WorkspaceReq};
    /// let pool = Pool::builder().threads(2).acquire_timeout(std::time::Duration::from_secs(10)).build()?;
    /// let team = pool.into_team(2).expect("an idle pool");
    /// let req = WorkspaceReq { per_member: Layout::from_size_align(1 << 16, 64).unwrap(), per_domain: None };
    /// team.exec(2).team(|mut t| {
    ///     let mut r = t.reserve(&req).unwrap();
    ///     for _ in 0..3 {
    ///         r.run_with(|_p, ws| {
    ///             let s = ws.member_scratch();
    ///             assert_eq!(s.len(), 1 << 16);
    ///             s[0].write(1); // the first write decides the page's node
    ///         }).unwrap();
    ///     }
    /// }).unwrap();
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn run_with<F>(&mut self, f: F) -> Result<(), WorkspaceError>
    where
        F: Fn(&Participant<'_>, &mut Workspace<'_>) + Sync,
    {
        let map = self.team.resolved_arc();
        let ws = self.ws;
        let ids = self.team.ids;
        let geo = Self::geometry(&ws, ids, &map)
            .ok_or(WorkspaceError::InvalidRequest("nesting too deep"))?;
        let (member, domain, member_size, grow) =
            (self.member, self.domain, self.member_size, self.grow);
        let failed = AtomicUsize::new(0);
        let body = |p: &Participant<'_>| {
            let me = p.index();
            let slot = geo.slot(me);
            let panel = domain.map(|d| (geo.panel(me), d));
            let grows_panel = geo.places[me].domain_rank == 0;
            let Some((scratch, panel)) = participant_view(
                ws.store,
                &Mine {
                    slot,
                    member,
                    member_size,
                    panel,
                    grows_panel,
                },
                grow,
                &failed,
                // One barrier, internal to the grow phase: every entry is
                // there (or the failure is recorded) before any consumer code.
                || p.barrier().is_ok(),
            ) else {
                return;
            };
            let mut w = Workspace {
                scratch,
                place: geo.places[me],
                panel,
            };
            f(p, &mut w);
        };
        self.team.reborrow().run_with(body);
        match failed.load(Ordering::SeqCst) {
            0 => {
                self.grow = false;
                Ok(())
            }
            bytes => Err(WorkspaceError::Alloc { bytes }),
        }
    }

    /// Splits the team under this reservation, like
    /// [`TeamExec::split`]: the children may reserve in turn, and their
    /// entries are disjoint from this reservation's, which stay valid and
    /// untouched until it drops.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSplit`](crate::Error::InvalidSplit) as `split`.
    pub fn split<F>(self, sizes: &[usize], f: F) -> Result<(), crate::Error>
    where
        F: for<'c> Fn(usize, TeamExec<'c>) + Sync,
    {
        let mut this = self;
        this.team.reborrow_nested().split(sizes, f)
    }

    /// Divides the team into `children` equal parts under this reservation,
    /// like [`TeamExec::fork`]; see [`split`](Self::split).
    pub fn fork<F>(self, children: usize, f: F)
    where
        F: for<'c> Fn(usize, TeamExec<'c>) + Sync,
    {
        let mut this = self;
        this.team.reborrow_nested().fork(children, f);
    }
}

impl Drop for WorkspaceReservation<'_> {
    fn drop(&mut self) {
        let map = self.team.resolved_arc();
        if let Some(geo) = Self::geometry(&self.ws, self.team.ids, &map) {
            let store = self.ws.store;
            let grow = self.grow;
            // Some promised growth may be undelivered: release it under the
            // store lock. A warm reservation has none and stays lock-free.
            let _guard = grow.then(|| store.lock.lock().unwrap_or_else(PoisonError::into_inner));
            geo.each(0, self.domain.map(|_| 0), |e, _| {
                if grow {
                    store.release_pending(e);
                }
                e.busy.store(false, Ordering::Release);
            });
        }
    }
}

impl fmt::Debug for WorkspaceReservation<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkspaceReservation")
            .field("per_member_bytes", &self.member)
            .field("per_domain_bytes", &self.domain)
            .field("grow", &self.grow)
            .finish()
    }
}

impl TeamExec<'_> {
    /// Checks that `req` fits this region's entries and holds them: leader-only,
    /// it allocates nothing and dispatches nothing (§4.3).
    ///
    /// It computes, for the region's placement, the entries each participant
    /// and domain borrows and the bytes they need against the cap
    /// ([`Team::workspace_stats`](crate::Team::workspace_stats)), counting the
    /// pending growth promised to live reservations as well as retained pages.
    /// Over the cap, it frees every idle entry and tries once more. On success
    /// the entries stay held and their pending growth is committed until the
    /// reservation drops; the first section of a reservation with entries too
    /// small grows them ([`WorkspaceReservation::run_with`]).
    ///
    /// # Errors
    ///
    /// * [`WorkspaceError::NoWorkspace`] for a token that has no team (a plain
    ///   pool token, a serial token): the caller uses its own storage, and
    ///   never switches routes after another error.
    /// * [`WorkspaceError::ExceedsCap`] over the cap.
    /// * [`WorkspaceError::InvalidRequest`] for a zero size, an alignment above
    ///   the page size, or nesting deeper than eight reservations.
    ///
    /// # Examples
    ///
    /// ```
    /// use core::alloc::Layout;
    /// use threadteam::{Exec, WorkspaceError, WorkspaceReq};
    /// let req = WorkspaceReq { per_member: Layout::new::<u64>(), per_domain: None };
    /// Exec::serial().team(|mut t| {
    ///     assert_eq!(t.reserve(&req).unwrap_err(), WorkspaceError::NoWorkspace);
    /// }).unwrap();
    /// ```
    pub fn reserve(
        &mut self,
        req: &WorkspaceReq,
    ) -> Result<WorkspaceReservation<'_>, WorkspaceError> {
        let ws = self.ws.ok_or(WorkspaceError::NoWorkspace)?;
        let page = page_size();
        let invalid = WorkspaceError::InvalidRequest;
        let round = |l: Layout| -> Result<usize, WorkspaceError> {
            if l.size() == 0 {
                return Err(invalid("zero size"));
            }
            if l.align() > page {
                return Err(invalid("alignment above the page size"));
            }
            round_up(l.size(), page).ok_or(invalid("size overflows"))
        };
        let member = round(req.per_member)?;
        let domain = req.per_domain.map(round).transpose()?;
        let map = self.resolved_arc();
        let geo = WorkspaceReservation::geometry(&ws, self.ids, &map)
            .ok_or(invalid("nesting too deep"))?;
        let grow = ws.store.acquire(&geo, member, domain)?;
        Ok(WorkspaceReservation {
            team: self.reborrow(),
            ws,
            member,
            domain,
            member_size: req.per_member.size(),
            grow,
        })
    }
}

impl WorkspaceStore {
    /// The cap check, the claim of a reservation's entries and the commitment
    /// of their pending growth (§4.5): returns whether any entry must grow.
    fn acquire(
        &self,
        geo: &Geometry<'_>,
        member: usize,
        domain: Option<usize>,
    ) -> Result<bool, WorkspaceError> {
        let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        let limit = self.limit();
        let (mut required, mut delta, mut held, mut short, mut oversized) =
            (0usize, 0usize, false, false, false);
        geo.each(member, domain, |e, need| {
            held |= e.busy();
            // Per entry: any entry below its need makes the section grow.
            short |= e.bytes() < need;
            oversized |= e.bytes() > need;
            required = required.saturating_add(need);
            delta = delta.saturating_add(need.saturating_sub(e.bytes()));
        });
        if held {
            return Err(WorkspaceError::InvalidRequest(
                "an entry is held by a live reservation",
            ));
        }
        let over = |committed: usize, need: usize| committed.saturating_add(need) > limit;
        if required > limit {
            // The request alone does not fit: nothing to clear can help.
            return Err(WorkspaceError::ExceedsCap {
                configured: limit,
                retained: self.retained.load(Ordering::Acquire),
                required,
            });
        }
        let claim = |on: bool| geo.each(member, domain, |e, _| e.busy.store(on, Ordering::Release));
        claim(true);
        // `committed` includes pending growth promised to live reservations.
        if over(self.committed.load(Ordering::Acquire), delta) {
            // Retained idle entries or other reservations' commitments block
            // it: clear the idle ones (this reservation's own are held now, so
            // they survive), then retry.
            self.free_idle();
            if over(self.committed.load(Ordering::Acquire), delta) {
                if !oversized {
                    claim(false);
                    return Err(WorkspaceError::ExceedsCap {
                        configured: limit,
                        retained: self.retained.load(Ordering::Acquire),
                        required,
                    });
                }
                // Too big entries of ours would shrink to the request: free
                // them too, they regrow in full.
                geo.each(member, domain, |e, _| e.free(self));
                if over(self.committed.load(Ordering::Acquire), required) {
                    claim(false);
                    return Err(WorkspaceError::ExceedsCap {
                        configured: limit,
                        retained: self.retained.load(Ordering::Acquire),
                        required,
                    });
                }
                short = true;
            }
        }
        geo.each(member, domain, |e, need| {
            self.commit_pending(e, need.saturating_sub(e.bytes()));
        });
        Ok(short)
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests;
