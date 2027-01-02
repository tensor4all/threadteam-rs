//! OpenMP-style thread teams and CPU placement for HPC code in Rust.
//!
//! `threadteam` gives a numerical library or application explicit control over
//! how many threads run, where they run and how they wait: teams whose
//! participants run concurrently and meet at barriers, participant pinning,
//! libgomp-style waits and a per-call width chosen from measured dispatch
//! costs. It is the CPU execution layer of the tensor4all stack but does not
//! depend on it.
//!
//! The token's owner is the single place that starts tasks. Kernels never see a
//! scheduler type: they take an [`Exec`], a token for `budget` slots of a
//! [`Pool`], and split it with [`Exec::fork`], [`Exec::for_ranges`],
//! [`Exec::broadcast`] or [`Exec::external`].
//!
//! * A [`Pool`] is built once by its owner with [`Pool::builder`].
//! * [`Exec::new`] mints a token from a pool; [`Exec::serial`] needs none.
//! * A token is not `Clone`/`Copy`; entries consume it; splits conserve slots.
//! * Serial, budget-one and one-task entries run inline and never reach any
//!   scheduler, so the process-global Rayon pool is never started implicitly.
//!
//! # Features
//!
//! * `parallel` (default): run on a private pool. Without it the same types
//!   exist, every pool has width 1 and every entry runs inline.
//! * `ledger`: test support, see the `ledger` module (compiled only with this feature).
//!
//! # Examples
//!
//! ```
//! use std::sync::atomic::{AtomicUsize, Ordering};
//! use threadteam::{Exec, Pool};
//!
//! let pool = Pool::builder().threads(4).build()?;
//! let mut exec = Exec::new(&pool, 4)?;
//!
//! // Phase 1: data-parallel loop.
//! let total = AtomicUsize::new(0);
//! exec.reborrow().for_ranges(1000, 64.try_into().unwrap(), |r| {
//!     total.fetch_add(r.len(), Ordering::Relaxed);
//! });
//! assert_eq!(total.into_inner(), 1000);
//!
//! // Phase 2: two independent parts, each with its share of the slots.
//! exec.fork(2, |_i, child| {
//!     assert!(child.budget().get() <= 2);
//! });
//! # Ok::<(), threadteam::Error>(())
//! ```

mod affinity;
mod awake;
mod cost;
mod cpulist;
mod domain_map;
mod error;
mod exec;
#[cfg(feature = "ledger")]
pub mod ledger;
mod park;
mod pin;
mod placed;
mod places;
mod policy;
mod pool;
mod probe;
mod reserve;
mod sched;
mod split;
mod sync;
mod team;
#[cfg(feature = "test-hooks")]
pub mod test_hooks;
mod topology;
#[cfg(feature = "trace")]
pub mod trace;
mod track;
pub use placed::{PlacedBytes, PlacedRequest, PlacementAllocError};
mod workspace;

pub use affinity::{affinity_mask, AffinityError};
pub use cost::{
    pays_at, width_for_by, width_for_split_by, width_profile_by, DispatchCosts, DispatchKind,
    HostClass, SplitCost, TransferRate, WidthCosts, PAYS,
};
pub use cpulist::parse_cpu_list;
pub use domain_map::{DomainKey, NodeKey, ParticipantPlace, PerfClass};
pub use error::{CalibrationError, Error, Refused};
pub use exec::Exec;
#[cfg(loom)]
#[doc(hidden)]
pub use park::Parker;
#[cfg(loom)]
#[doc(hidden)]
pub use park::{Barrier, Completion, Group, Latch, SlotParker, Waiter, WakeGen};
pub use places::{DomainLevel, Places, ProcBind};
pub use policy::{raise_current_thread_qos, Qos, WaitOverride, WaitPolicy};
#[doc(hidden)]
pub use pool::WaitCounters;
pub use pool::{spawned_workers, Pool, PoolBuilder};
pub use reserve::{IntoTeamError, Team};
pub use team::{Cancelled, Participant, TeamExec};
pub use topology::{CoreId, Topology, TopologyError};
#[cfg(loom)]
#[doc(hidden)]
pub use workspace::GrowModel;
pub use workspace::{
    DomainPanel, Workspace, WorkspaceError, WorkspaceReq, WorkspaceReservation, WorkspaceStats,
};

#[cfg(test)]
mod tests;
