# Changelog

All notable changes to `threadteam` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the crate follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Entries start at
0.5.0; earlier releases are not recorded here.

## [Unreleased]

### Changed (breaking)

- **A `Team` pins every participant once, when it is made (#154):** `Pool::into_team` pins the calling thread (the
  leader) and the members, checks the result, and the placement stays for the life of the `Team`. A fresh token per
  operation makes no `sched_setaffinity` on that thread (two before, and one more per member for a whole-team scope); a
  token used on another thread can take a temporary pin there, for a section or a scope. The caller's
  original mask comes back when the `Team` is released, also on unwind, and no longer between tokens: **threads, vendor
  thread pools and child processes the leader starts meanwhile inherit one CPU** unless `TeamExec::external` starts
  them.
- **`Team` is neither `Send` nor `Sync`.** Move the `Pool` to the driving thread and make the `Team` there. `Pool` and
  `Exec` are unchanged.
- **A second `Team` with workers on a thread that leads one is refused** with `Refused::AlreadyLeads`, pinned or not; the
  error gives the pool back. A `Team` of width 1 is allowed next to another one.
- **A `Team` of width 1 pins nobody, also under `PoolBuilder::cpus`:** it has no worker, its leader stays where it is and
  its token reports no place. Its entries pinned and restored the caller before (#108). A plain one-slot token is still
  pinned to the set (#106).
- **A refused pin fails `into_team`** with `Refused::PinFailed`, after undoing the others. It was ignored before.
- **A worker whose affinity-mask restore fails after a reservation is kept out of new teams until the restore succeeds
  (#154).** It ran Rayon work on the reservation's CPU before. The pool is one worker short meanwhile: team scopes that
  need it, and an `Exec::broadcast` on a plain token that finds it when it starts, return `Refused::Unavailable`. A team
  scope that would leave no other worker to serve Rayon is refused also when the restore fails while it opens. The
  worker still runs the jobs in its own Rayon queue, on the CPU it has, while a broadcast that started before or an
  `Exec::external` call is under way: its share of that broadcast, or of any `rayon::broadcast` in the callback. Two
  reservations can hold every worker; when one ends this way, a plain `fork` by the leader of the other waits until the
  mask is back.
- **A whole-team scope no longer places the team again**, and an `Exec::proc_bind` clause on a `Team`'s token moves
  nobody. Change the granularity by splitting the budget.
- **`Exec::team` on a `Team`'s token wakes the token's sleeping members without waiting for them (#154).** The pin
  section of a whole-team scope woke them before. Without either, the narrow first sections of a blocked factorization
  after a pause woke them one section after another. The wake publishes no section, joins nobody and takes no lock that a
  member can hold; with nobody asleep it is one atomic load. It makes no affinity call, and on the thread that made the
  `Team` neither does the rest of the opening; a token used on another thread can pin that thread for the scope, which is
  two calls. An oversubscribed scope wakes nobody; that is decided when the root scope opens, and reborrowed, narrower and
  child tokens inherit it.
- **`TeamExec::external` widens only the placement its own scope stands on (#154).** On the thread of a placed `Team`, a
  serial scope (`Exec::serial().team(..)`), or a scope of another pool that was not placed, widened the `Team`'s leader
  before. It is now a plain call, which runs on the leader's one CPU. Call `external` on a scope of the `Team`'s own token.
  With `debug_assertions` on, a call that the placement of such a `Team` confines to one CPU panics before the callback.
- **New public method `TeamExec::widenable(&self) -> bool` (#154):** whether `TeamExec::external` would widen the calling
  thread now, that is, whether the scope stands on the thread's placement. One thread-local read; it never panics.
- **`Exec::external` on a `Team`'s token costs more per call, and `TeamExec::external` less (#154).** Each member lent by
  `Exec::external` takes its own mask for the call and its CPU again after it. Measured on one host, not bounds: medians
  with an empty callback and a fresh token per call (`benches/pin_once.rs -- external`, Ryzen AI 9 HX 470):
  `Exec::external` 2.48 -> 2.70 us at 4 threads (within the noise) and 1.97 -> 2.66 us at 8; a team scope with one
  `TeamExec::external` 6.06 -> 2.17 us at 4 threads (3.89 us less) and 7.48 -> 2.18 us at 8 (5.30 us less). The known library caller of the first is
  `fftw_region` in `tenferro-fft`, for threaded FFTW plans on a team token: it makes two calls per transformed axis (plan
  and execute), so about 0.4 us more per one-dimensional FFT at 4 threads and 1.4 us at 8.

### Fixed

- **Members lent by `Exec::external` go back to their CPUs before they do team work again (#154)**, also on unwind. They
  kept their whole mask until the next whole-team root scope.
- **What foreign code does to a lent member's affinity ends with the call (#154):** the member returns to its CPU, and its
  mask from before the reservation comes back at the release. A member that the system does not let back on its CPU runs
  no team work: its share panics on the leader, until a retry at a later section succeeds. A share that catches the panic
  and goes on fails at its end.
- **A worker claimed right after a pinned scope no longer carries that pin into an unpinned one**, nor does it try to
  return to the CPU of the earlier reservation when that return had been refused (#154).
- **A worker that waits inside a plain `fork`, `for_ranges` or `broadcast`, or in the callback of `Exec::external`, joins
  no team (#154).** It could be claimed there, and the call then returned only after that team ended. An acquisition that
  counted on such a worker returns `Refused::Unavailable`.
- **A leader no longer waits for a member that is on its way to sleep (#154).** Publishing a section, lending and
  releasing members took a mutex that the member holds between its last check and its sleep, so a member descheduled there
  held up the leader. A member now sleeps in `std::thread::park`.
- **`PoolBuilder::acquire_timeout(Duration::MAX)` no longer panics in an acquisition**, which left members reserved.
- **A `Pool` built by a placed leader starts its workers on the leader's whole CPU set**, not on its one CPU.

### Added

- **`affinity_mask()` and `AffinityError` (#151):** the calling thread's CPU affinity mask as ascending
  OS CPU ids on Linux, distinguishing an unreadable mask (`AffinityError::Unreadable`) from a platform
  without per-thread CPU affinity (`AffinityError::Unsupported`). `parse_cpu_list` is the crate's one
  CPU-list parser and refuses malformed input (`AffinityError::Malformed`); topology sysfs files keep
  skipping malformed pieces.

## [0.7.6] - 2026-12-29

### Changed

- **`Topology::from_sysfs` reads far less sysfs (#147, #148):** it walks each CPU's `cache/index*` data once and
  reuses that walk for CPUs covered by the last-level cache's `shared_cpu_list`, reads `physical_package_id` once per
  package, treats every CPU as its own core when `cpu/smt/active` is `0`, and stops reading `cpu_capacity` after the
  first CPU without it. On the 2 x 9242 tree from the issue, file opens drop from 2,597 to 51 and directory listings
  from 290 to 6, with the same detected topology. Hybrid x86 hosts and CPUs whose cache tree differs from the
  representative's are still walked in full. No public signature changed.

### Fixed

- **`Exec::reborrow` on a child of a fork no longer updates a count its siblings share (#143):** the children of
  `fork`, `fork_sized` and `fork_sized_slots` borrow the parent's placement from the fork's frame instead of each
  holding an `Arc` of it, so lending a child token for many small kernels does not contend between the children. No
  public signature or lifetime changes.

## [0.7.5] - 2026-12-27

### Added

- **`TeamExec::workspace_member_limit(&self) -> Option<usize>`:** the largest `per_member` size that every
  participant of the team can hold at once under the workspace's cap: the cap over the team's width, rounded down to
  pages. It is the same on every token of the team, `split` and `fork` children included, and `None` without a
  workspace. A caller can choose between the workspace and its own storage from sizes, before it reserves. Existing
  APIs are unchanged.

### Fixed

- **Workspace cap under concurrent reservations (#139):** reservation admission now counts the pending growth promised
  to live reservations in addition to actual retained pages, evicting idle entries as needed so concurrent split/fork
  children within the per-member limit stay within the cap. `WorkspaceStats::retained_bytes` remains the actual retained
  bytes. A later request on an idle oversized entry smaller than that entry may free and regrow it.

## [0.7.4] - 2026-12-19

### Added

- **`TeamExec::allocate_placed` (#136):** allocates caller-owned, NUMA-placed byte buffers.
  The new `PlacedRequest`, `PlacedBytes`, and `PlacementAllocError` types describe requests,
  expose the buffers and their placement, and report allocation failures. Existing APIs are unchanged.

## [0.7.3] - 2026-12-19

This is a patch release that declares the MSRV and fixes building on Rust 1.89; nothing is removed or changed in
signature.

### Changed

- **MSRV declared as Rust 1.89:** `Cargo.toml` sets `rust-version = "1.89"`, and CI has an MSRV job that builds and
tests the crate with Rust 1.89.0.

### Fixed

- **Builds on Rust 1.89:** the three x86 `__cpuid_count` call sites in `src/topology.rs` are wrapped in `unsafe`
blocks, where the intrinsic is unsafe on Rust 1.89; behaviour is unchanged.

## [0.7.2] - 2026-12-17

This is a patch release that adds two methods (#129); nothing is removed or changed in signature.

### Added

- **`WorkspaceReservation::ensure(&mut self) -> Result<(), WorkspaceError>` (#129):** grows every entry the
  reservation needs only when some entry is too small, on the same threads with the same placement and the same
  `Alloc` failure as the grow phase of `run_with`. Once ensured, `ensure` and the next `run_with` do no grow work;
  a warm `ensure` allocates nothing and dispatches no section. A colmat driver can reserve and ensure its plan's
  bound at entry, release the reservation, and let later reservations of the same entries find them already large enough.
- **`TeamExec::has_workspace(&self) -> bool` (#129):** whether `reserve` on this token can avoid
  `WorkspaceError::NoWorkspace`. Stable for the token's life and inherited unchanged by `reborrow`, `split` and
  `fork` children.

## [0.7.1] - 2026-12-16

This is a patch release although it adds API (`Team::exec_mut`, `Exec::may_pay`, `ledger::team_activations`) and
changes how team waits spin, yield and nap (#9, #13, see **Changed**). Nothing is removed or changed in signature, so
every `threadteam = "0.7"` pin takes it, which is why it ships as 0.7.1 and not 0.8.0.

### Added

- **`Team::exec_mut(&mut self, budget)` for an owner that holds its team exclusively (#123).** The `&mut` borrow
  rules out a second token at compile time, so the call takes no leader gate, never blocks and has no busy or re-entry
  case; it returns the ordinary non-`Clone` `Exec`, with the budget clamped as `exec` clamps and the team's capability,
  workspace, placement queries, pricing, broadcast eligibility and child budgets unchanged. The root setup `exec` does
  at mint (the leader pin owner of #77, the oversubscription probe, the members' spin budget) and the pin release at
  drop are deferred to the first entry of two or more participants made through the token, a `reborrow`, a `limit`
  or a child (`fork` / `fork_sized` / `fork_sized_slots` over two or more tasks, `for_ranges` over two or more ranges,
  a wide `broadcast` or `team` scope, an `external` call that lends members, calibration), once for all of them. A
  token that only prices, reborrows, narrows, runs zero work, a refused split, inline work or one task does no mutex
  operation, thread-id read, notification, owner allocation or release, mask probe or spin-budget write. The inline
  pin of an explicit CPU set (#106, #108), placement metadata and workspace calls work as on a shared token.
  `Team::exec` and `Team::try_exec` are unchanged.
- **`Exec::may_pay(estimate, min_sections)` (#123):** an O(1) necessary condition for parallel work, for tree
  policies that decide per node (tensor4all/strided-rs#589). `false` guarantees that no width in `2..=budget` pays
  `estimate` at `min_sections` sections or more; `true` leaves the decision to the caller. It is
  `pays_at(estimate, min_sections, row.min())` on the token's effective dispatch row (calibrated when installed),
  `false` on a serial token and `true` for zero sections otherwise. It enumerates no width, member or node and does
  not set up an exclusive root.
- **`ledger::team_activations(root)`** (feature `ledger`, #123): how many times the root setup of a team token ran:
  1 for a token from `exec` / `try_exec` (set up at mint), 0 or 1 for a token from `exec_mut`.

### Changed

- **`WidthCosts::min` is O(1)** (#123): the minimum over the anchors is cached when the row is built. Same value.
- **`Exec::width_for` and `Exec::width_for_split` reject an estimate no width can pay before any scan** (#123): one
  row snapshot (calibrated when installed); below `PAYS * sections * row.min()` they return 1 without reading the node
  count or any width, which is what the scan returned. Otherwise the scan, its NUMA, prefix, transfer and tie behavior
  are unchanged. `width_for_by` and `width_for_split_by` take an arbitrary cost function and stay exact scans.

- **Every team wait is staged, and the waits throttle when the process is oversubscribed (#9, #13).** An idle member
  no longer yields on every poll after 2^14 PAUSEs: it spins the pool's `spin_polls`, yields 16 times, then returns to
  Rayon. The waits nobody wakes (`acquire` over yielding members, the cold claim, a member loop leaving a state,
  `Pool` drop) spin and yield the same way, then nap 50 µs per poll. While the participants of all live reservations
  in the process outnumber the CPUs, every wait episode spins at most 100 polls (libgomp's throttled count), also when
  each team fits its own CPU set. No public API change. `benches/fork_latency.rs` measures it.

- **Documented foreign-pool precondition extended to `Exec::broadcast` and cached-worker `PoolBuilder::build` (#90).**
  Plain-token `Exec::broadcast` (budget above one) intentionally keeps Rayon's stealing wait (not covered by the #89
  non-stealing submit-and-wait path for `fork` / `for_ranges` / `external`). `Exec`'s `# Placement`, `Exec::broadcast`,
  `PoolBuilder::build`, `README.md`, and `docs/design/placement.md` now state plainly that `broadcast` keeps the
  stealing wait, extend the foreign-pool precondition to `broadcast`, and document the cached-worker
  `PoolBuilder::build` affinity `broadcast` (its internal closure never waits on a job of the caller's pool, but it
  still uses Rayon's stealing wait and is not a steady-state entry). No runtime behavior change.

## [0.7.0] - 2026-12-07

This is a minor release of a 0.x crate: it removes `PinStrategy`, `PoolBuilder::pin_strategy`,
`PoolBuilder::pin_participants` and their readers (#88), and changes pinning and Team behavior (#111, see
**Changed**). A `threadteam = "0.6"` pin does not take it; move to `"0.7"`.

### Added

- Team workspace (#103; a section never hands out a short scratch or a null panel, `Alloc` reports the first refused size, the default cap sums every domain of the pool's topology, v1 specification §4 of tensor4all-meta `numa-workspace-v1.md`): `TeamExec::reserve(&WorkspaceReq)`
  -> `WorkspaceReservation` (`run_with(|participant, workspace| ..)`, `split`, `fork`), `Workspace::{member_scratch, place,
  domain_panel}`, `DomainPanel`, `WorkspaceError::{NoWorkspace, ExceedsCap, Alloc, InvalidRequest}`, `Team::{workspace_stats,
  set_workspace_limit, clear_workspace}`, `WorkspaceStats` and `PoolBuilder::workspace_limit`. A `Team` retains per-member
  slots and per-domain panels of fresh OS pages (`mmap` on Linux and macOS; page-aligned `std::alloc` elsewhere, where
  `VirtualAlloc` is not used yet), grown by the participant that uses them on its own thread after its pin, uninitialised and
  grow-only. `reserve` is a leader-only check that allocates and dispatches nothing; the first section of a reservation
  whose entries are too small starts with a grow phase closed by one barrier, and an OS refusal returns
  `WorkspaceError::Alloc` before any consumer code. Entries are keyed by node, participant and nesting depth, so a
  participant re-pinned to another node takes entries on that node and nested or concurrent children never share one.
  The default cap is `max(100 MiB, 2 × Σ L3 of the team's domains + 2 × width × L2)` (D9); over it, idle entries are cleared
  and the reservation is retried once, else `ExceedsCap { configured, retained, required }`. A plain `Pool` token has no
  workspace (`NoWorkspace`). `Team::set_workspace_limit` returns nothing: a limit below the retained bytes clears the idle
  entries first (the specification's wording, §4.5).
- `Topology::l2_bytes`, `Topology::with_l2_bytes`; `Topology::detect` / `from_sysfs` now read the L2 size and the
  last-level cache size (`cache_bytes`) of each CPU from `cache/index*/size` (D9 needs both).
- `PoolBuilder::cpus(&[CoreId])`, `CoreId`, `Topology::nodes()` and the errors `EmptyCpuSet`, `DuplicateCpu`,
  `CpuOutsideMask`, `ThreadsExceedCpus` (#76): a pool over an explicit CPU list. Regions place over the leader's mask
  cut to the list, and `Pool::topology()` describes that subset only. `nodes()` lists each node's CPUs in locality
  order, nodes in `NodeKey` order; a CPU the topology does not classify is left out. A width-1 region runs inline and
  unpinned, as without `cpus`, and oversubscription pacing still counts the leader's full mask.
- `Topology::from_cpu_sets` and `Topology::cache_bytes` (#76): a public programmatic constructor from `CoreId` sets
  (per socket, node, L3 domain and core) and optional per-CPU cache sizes, for a VM or container whose sysfs is
  wrong; malformed input is a `TopologyError`, never a panic.
- `Exec::calibrate_dispatch_costs(budget)` and `CalibrationError`: a library that holds only a token measures the
  team row of a running pool and installs it for every team-priced read of that pool: `Pool::dispatch_costs`, and
  `dispatch_cost`, `pays` and `width_for*` of team tokens (tokens minted before the call included) and of `TeamExec`
  (#92). A plain token's own reads keep the in-pool and outside rows. The method is the shipped
  `team/load10us-minus-10us` probe of `benches/dispatch_cost.rs`: back-to-back `for_ranges(w, 1, ..)` calls on a
  team token, whose shares spin for 10 us, minus those 10 us, at widths 2, 4 and 6 up to the token's budget plus the
  budget, a warm-up and the median of 9 batches per width, bounded by the wall-time `budget`. A token with team
  authority measures on itself; a plain token reserves its members for the call and measures on a team token over
  that reservation, placed as a `Team`'s whole-team scope places one. Install is all or nothing and one-shot: a width outside `0 < measured <= 10 * default`, a
  budget too small (refused before any section runs) or exhausted, or members that cannot be reserved install
  nothing. `Exec::serial()`, a token of one slot and a pool built with `PoolBuilder::dispatch_costs` fail without
  touching the table. Only the team row is replaced; the default rows are unchanged, and every team-priced read takes
  the effective row once per decision.

- **NUMA places and `proc_bind` (#88).** The API approved on #88:
  - `Topology` (`detect`, `from_sysfs(impl AsRef<Path>)`, `node_count`, `domain_count`, `socket_count`),
    `TopologyError`, `PoolBuilder::topology`, `Pool::topology`;
  - `Places` (`Threads`, `Cores`, `LlCaches`, `NumaDomains`, `Sockets`, `List`), `PoolBuilder::places`,
    `Pool::places`;
  - `ProcBind` (`Primary`, `Close`, `Spread`, `Auto`, `Unpinned`), `PoolBuilder::proc_bind`, `Pool::proc_bind`,
    `Exec::proc_bind` (the clause of one region);
  - `DomainLevel`, `PoolBuilder::auto_domain`, `Pool::auto_domain`;
  - `Error::EmptyLevelList` for an empty `places` or `proc_bind` list;
  - the per-participant map of a region: `Exec::{places, place, domains, domain_index}`,
    `TeamExec::{places, place, domains, domain_index}`, `ParticipantPlace`, `NodeKey`, `DomainKey`
    (`UNKNOWN`, `is_unknown`). The map says where the participants are pinned: it is resolved by the same function,
    over the leader's mask, that a root scope pins by, and cached in the pool, so a warm read of a fresh token
    allocates nothing. `domains()` is in order of first appearance in participant order; a region placed nowhere
    (pinning off, a mask or place with too few CPUs, a one-participant region, a serial token, off Linux) reports
    one `DomainKey::UNKNOWN` domain.
  - The children of `fork`, `fork_sized` and `TeamExec::split` inherit the place partition their parent's
    assignment left them, and are placed by the pool's entry for the next level (they re-bind no thread).

### Changed

- **Breaking (behavior): `Topology::detect` and `Topology::from_sysfs` now report cache sizes** (#111). `cache_bytes`
  was always `None` for a detected topology and now holds the last-level cache size of each CPU; `l2_bytes` is new.
  Code that treated `None` from a detected topology as "unknown" must handle `Some`. A CPU without a readable
  `cache/index*/size` still reports `None`.
- **Breaking (behavior): a `Team` now owns a workspace store** (#111). It retains fresh OS pages (`mmap`) for the
  reservations of `TeamExec::reserve`, up to the default cap `max(100 MiB, 2 × Σ L3 of the team's domains + 2 × width × L2)`
  (`PoolBuilder::workspace_limit`, `Team::set_workspace_limit`), until `Team::clear_workspace` or the team drops. A
  program that never calls `reserve` retains nothing. A plain `Pool` token has no workspace (`WorkspaceError::NoWorkspace`).

- **Breaking: `PinStrategy`, `PoolBuilder::pin_strategy` and `Pool::pin_strategy` are removed** (#88). The CPU
  order of a root team scope is now the place assignment over the leader's mask: participant `k` takes a CPU of
  the place `proc_bind` assigns it among the places of the pool's first `places` entry, classified by the pool's
  `Topology`. The default `[Auto, Close]` keeps a team that fits one NUMA node on it and spreads a wider one; the
  old `Spread` order (round-robin over nodes) is not reproduced by default, and `Pack` is
  `proc_bind(&[ProcBind::Close])` over `Places::Threads`. An explicit `Places::List` is honoured, and `Primary`
  pins (and the map reports it) like `Close` from the leader's place (documented divergence). Not verified on a
  multi-node host.
- **Breaking: `PoolBuilder::pin_participants(bool)` and `Pool::pin_participants()` are removed** (#88).
  `pin_participants(false)` is `proc_bind(&[ProcBind::Unpinned])` (a first entry of `Unpinned` turns placement off);
  `Pool::proc_bind()` reads the setting back. `Pool::pin_skips()` stays.
- **A region clause now pins on a pool set to `Unpinned`** (#88). `pin_participants(false)` was absolute; now an
  `Exec::proc_bind` clause other than `Unpinned` places its own root scope's members even when the pool's first
  `proc_bind` entry is `Unpinned` (and `Exec::proc_bind(ProcBind::Unpinned)` unpins one scope of a pinning pool).
- **A coarse place is filled one participant per CPU** (#88 §4). With places coarser than one CPU
  (`Cores`, `LlCaches`, `NumaDomains`, `Sockets`, a multi-CPU `List` entry) the `j`-th participant assigned to a
  place takes the place's `j`-th CPU in ascending order: members never stack on one CPU. A place with fewer CPUs
  than the participants assigned to it places nobody and counts in `Pool::pin_skips()`, as a mask smaller than the
  team already did (no wrapping). Example: `Places::NumaDomains` on two nodes of 48 CPUs with 96 participants
  puts one participant on every CPU.
- **Deferred: `dispatch_cost` priced by the selected participants** (#88 §6). The approved API prices width `k` at
  the node span of the first `k` participants a region's placement selects. Not in this release: a team token is
  still priced at its team's last placement at every width and a plain token at one node; the signatures will not
  change when it lands.

- **Behavior change for callers that are workers of another Rayon pool.** Such a caller of a plain token's `fork`,
  `fork_sized`, `fork_sized_slots` or `for_ranges`, or of any token's `external`, that enters the pool (more than one
  task; for `external`, a budget above one) no longer runs its own pool's jobs while it waits. Code whose
  submitted work waits, directly or through another thread, for a job of the caller's pool, or pools whose workers
  all enter each other at once, completed before and can now hang. The fix below states this as a precondition.

### Fixed

- **A plain token used on a worker of another Rayon pool no longer nests that pool's jobs on its stack.** `fork`,
  `fork_sized`, `fork_sized_slots`, `for_ranges` and `external` (the last on a team token too) called from such a
  worker entered the target pool with
  `ThreadPool::install`, whose wait runs the caller's own pool's jobs on the same stack; an outer `par_iter` whose
  items each made such a call nested until the process aborted with a stack overflow (threadteam-rs#89). The caller
  now submits the work with `ThreadPool::spawn` and blocks on a latch, running none of its own pool's jobs: the
  issue's loop of 20 000 items keeps a nesting depth of one. Three consequences:
  - **Precondition.** Work submitted from a worker of another pool must not wait, directly or through another thread
    (`join`/`scope`/channel), for a job of the caller's own pool; with no other worker of that pool free, such a call
    never returns, and a job queued for the waiting worker itself (one of a `broadcast`'s) never runs while the call
    waits, even with other workers free. Likewise, pools whose workers all enter each other at once never return. No public rayon-core API
    names the caller's pool, so the rule is documented (`Exec` placement, README, design record), not checked.
  - **One allocation** per entry from a worker of another pool that enters the pool (the job `spawn` boxes), besides the amortized blocks
    of Rayon's job queue; entries from other callers
    allocate what they did before.
  - **Cost.** Such an entry now costs about what the same entry costs from a plain thread, and 2 to 2.5 times what
    it cost before this change (`benches/foreign_entry.rs`, budget 4, run on this change and on the commit before it
    on an Apple M2).

  `broadcast` from a worker of another pool, and `Pool::build` on reused workers called from one, still wait inside
  Rayon and nest (threadteam-rs#90). Plain threads and workers of the target pool are unchanged.

## [0.6.1] - 2026-11-22

This is a patch release although it adds API (`width_profile_by`, `WidthCosts::with_multi_node`, `at_nodes`) and
moves the transfer row from 41 to 43 ns/KiB on every host class except `aarch64-apple`, which can change the width a `width_for_split` call returns.
Nothing is removed or changed in signature, so every `threadteam = "0.6"` pin takes it, which is why the fixes below
ship as 0.6.1 and not 0.7.0.

### Changed

- **The resident-transfer row is the measured one.** `TransferRate::for_class` charges 43 ns/KiB on
  `x86_64-avx512` (was the provisional 41) and on every unmeasured class, as the slowest installed class row. The
  rate is
  the adopted in-tree `benches/resident_split.rs` row on a 2 x Xeon Platinum 9242, one die, hot, mode `D`,
  `k = 4..24`, 256 KiB–1 MiB: range 39.3–46.8 ns/KiB over the 24 one-die cells (threadteam-rs#27); the cross-die rate (about 70) is recorded
  in `docs/design/thresholds.md` §3.8 but is not installable, because the row is keyed by host class and not by the
  team's node spread. Width decisions for caller-resident sections get slightly stricter; no API change.

### Added

- `width_profile_by(estimate, sections, budget, cost, out)`: the width `width_for_by` returns at
  every ceiling `1..=budget`, in one pass and without allocating (#74). `out[b - 1]` equals
  `width_for_by` at ceiling `b`, including the `pays` filter, the `Duration::MAX` skip,
  `sections == 0` and the strict-improvement tie rule; `out.len()` must equal `budget`.
- `WidthCosts::with_multi_node(step, per_participant)` and `WidthCosts::at_nodes(width, nodes)`: an installable
  multi-node term (#68). A section whose participants span two or more NUMA nodes costs
  `step + per_participant * width` on top of the row; the row stays the single-node cost. A team token is priced
  at the nodes its own placement put its leader and members on; an unplaced team and a plain token at one node.
  Every built-in row has no term, so no cost changes; `docs/design/thresholds.md` gives a measured 4-node term as
  an override.

### Fixed

- **The leader's pin is held for the life of a team token, not taken again at every outermost section**
  (threadteam-rs#77). 0.6.0 pinned the leader for each outermost `fork`, `for_ranges` or `broadcast` of a token and
  gave the caller its whole set back at the end of it: one `sched_getaffinity` and two `sched_setaffinity` per
  entry, and a leader that sat on a member's CPU in between. The first outermost entry of a token now pins it under
  the token's own owner id and dropping the token gives the caller its set back; every entry in between reads the
  mask, finds `{S[0]}` and skips both writes. An empty `reborrow().team(|_| ())` at width 2/4/8 on evo_vpn went from
  2772/2779/2774 ns to 209/210/210 ns (0.5.1: 6 ns), and an empty `reborrow().for_ranges(..)` from 3286/3440/3809 ns
  to 626/782/1141 ns (0.5.1: 448/657/1107 ns). A token minted per call still takes one pin per token, so that shape
  is unchanged (3729/3926/4351 ns against 3747/3925/4291 ns) and `into_team` still pins nothing (#52).
- **A mint no longer writes the reserved members' spin budget when the value is unchanged**
  (#67). The field shares its cache line with `gen`, which waiting members poll, so the store
  invalidated one line per member per mint: at width 96 with spinning members a mint cost 15.2 µs
  against 0.2 µs at width 1 (the reporter's Xeon 9242 measurement). The value changes only when
  the oversubscription decision flips, so the store is skipped in the common case.

## [0.6.0] - 2026-11-10

### Added

- `PinStrategy { Spread, Pack }`, `PoolBuilder::pin_strategy` and
  `Pool::pin_strategy`. The enum is **closed**: adding a strategy later is a
  minor bump, not a silent non-breaking addition, because it can change where a
  team lands without the caller opting in. `Pack` is the 0.4-0.5 placement
  (`S[k]`). The reporter of #57 measured packed
  against unpinned on a 4-node host: 39 against 52 µs warm, 190 against 121 µs
  on a fresh destination (their measurement; not reproduced here, no multi-node
  host in this fleet).

### Changed

- **Pinned teams spread over the NUMA nodes of the caller's mask by default**
  (#57). Member `k` of a root team scope used to take `S[k]`, the `k`-th CPU of
  the caller's mask, so a team narrower than `S` sat on its lowest CPUs and, on
  a multi-socket host, on its first NUMA nodes, where first-touch then put a
  fresh destination's pages. Participants now go round-robin over the nodes `S`
  spans, ascending within a node (`PinStrategy::Spread`); the leader is still on
  `S[0]`, nothing leaves `S`, nothing wraps. On a one-node mask the placement is
  unchanged.

### Fixed

- **A root scope narrower than its team places its leader** (#53). The leader of
  a `Team` token is pinned to the CPU the members' placement left free, `S[0]`,
  for a whole-team root scope (`pin::LeaderPin`) and for a narrower one like a
  reborrowed scope (`pin::home_pin`). Since #52 only the whole-team scope placed
  it, so `team.exec(2).team(|t| t.run_with(...))` on a team of three ran its
  leader on the caller's whole mask, i.e. on the CPUs its members are pinned
  to; reached through `reborrow` it was placed. Both paths now place the leader
  when the caller's mask holds that CPU, and the narrow scope still moves no
  member and stays out of `pin_skips`.
  Regression test: `a_narrower_root_scope_places_its_leader_on_the_teams_home`
  (Linux, skipped below 3 allowed CPUs).
- **`Pool::into_team` no longer pins the calling thread** (#52). The leader of a
  `Team` token is placed on `S[0]` for the one section it dispatches, and has
  its own mask back when the section ends; nothing is pinned for the team's
  life. 0.5.0's `pin::TeamPin` left the caller of `into_team` on `{S[0]}` until
  the `Team` was dropped, so a vendor thread pool (MKL, OpenBLAS) or a plain
  thread started from that thread while the engine lived inherited one CPU: an
  engine's construction thread is not ours. Measured on evo2 (32 CPUs, width
  8): the caller's `Cpus_allowed_list` is `0-7` before `into_team`, `0` after it
  and in everything started from there on 0.5.1, and `0-7` throughout now. The
  leader is still on `S[0]` in 40 of 40 calls (0.5.1: 0 of 40 with the caller
  off `S[0]`, 5.9 ms per call against 10 us). The pin costs one
  `sched_getaffinity` and two `sched_setaffinity` calls per outermost section
  of a team token that opens no scope. A token section with a nonzero `home`
  inside a placed scope pays the read and no write; a `TeamExec` section pays
  neither.
  `pin::TeamPin` is replaced by one record on the `Team` (`pin::Home`, the CPU
  no member takes), which pins nothing: a whole-team root scope writes it and
  the sections read it. Other threads are no longer second class: a token used
  on another thread places that thread for its sections too, inside its own
  mask.

- **Minting a token no longer reads the CPU count from the kernel every time**
  (#62). `Team::token` decides oversubscription from `pin::available()`, which
  called `sched_getaffinity` on Linux or `std::thread::available_parallelism`
  (`sysconf` then `__sysctl`, ~216 ns on macOS) on every mint; the reporter put
  about 90% of a mint on that read, so a caller that mints once per small
  operation paid a syscall every time. The count is now memoised per thread. It is
  rewritten by `pin::note_count` from the pin section of a root scope, which reads
  the mask in any case, and forgotten by every mask this crate sets or restores on
  the thread (leader pin, home pin, member restore, unpin), so a count another
  library changes survives at most until the next whole-team scope of a team of two
  or more. Three cases have no refresh path: a team of one participant, any scope of
  a pool with participant pinning off, and any platform but Linux (a Windows
  process-affinity change is not observed at all; on macOS `available_parallelism`
  is the boot CPU count). A mint reads the mask only on a miss, the first on a thread
  or the first after this crate moved it; every other mint takes the count the thread
  had. That count decides the spin budget of a scope, the member waits and, through
  the same flag, the joining leader and barrier waits; nothing else. That is the
  cost of not reading on every mint. Measured on the macOS arm host (`Pool` of 4,
  then `into_team`, 1e6 x `try_exec(4)` and drop): 216.2 and 215.8 ns per mint at
  `b94ab94`, 48.1 and 46.8 ns with the memo; on evo2 (Linux x86_64, 32 CPUs): 275.9
  and 275.4 ns against 141.3 and 141.0 ns. Regression tests:
  `the_cpu_count_is_memoised_until_this_crate_moves_the_thread`,
  `a_mask_changed_by_another_library_is_seen_by_the_scope_that_follows` and
  `a_pool_with_pinning_off_never_refreshes_the_count` (Linux).

## [0.5.1] - 2026-11-07

A `Team` created on 0.5.0 paced its own members by its leader's one-CPU mask.
0.5.0 pins the thread that creates a `Team` to `{S[0]}` for the team's life,
and `Team::exec` then decided oversubscription against that mask. So every team
of two or more participants, whose mask `S` had a CPU for each participant and
was therefore not oversubscribed, ran with its members' spin budget cut to
`THROTTLED_POLLS`. The same flag was carried into `fork_sized`, `for_ranges` and
`broadcast` reached without opening a team scope (#33). 0.5.1 decides this by
the team's width instead: `Team::token` no longer consults the post-pin mask on
the leader the team placed, and `pin::available` answers `|S|` on a leader this
crate placed (#49). A `Team` whose `S` has fewer CPUs than participants is
still paced. No public API changes, so this is a patch release.

## [0.5.0] - 2026-11-06

The leader of a team is pinned, where 0.4.0 only moved it. Inside a placed team
scope the leader's affinity mask is `{S[0]}`, the one CPU no member takes, for
as long as the scope or the `Team` lives; it no longer keeps all of `S`.

### Breaking

The minor bump is for the surface below.

- **`Pool::leader_moves()` is removed** (#45). It returned the count and total
  time of the per-section leader moves, and the moves it counted are gone. It
  was `#[doc(hidden)]`, so it never appeared in rustdoc or in
  `cargo public-api`; a caller who used it can grep for `leader_moves`.
- **The per-section leader nudge is removed** (#45). Internally this is
  `Awake::place_leader`, `pin::nudge_to`, and the `leader_home`,
  `leader_moves` and `leader_move_ns` counters of `Awake`. All of them were
  `pub(crate)`; the only public trace was `Pool::leader_moves()`.
- **The `Team`-lived leader home is removed** (#45): the `home` field of `Team`
  and of `TeamAuth`, and the `home` argument of the internal `split_raw` and
  `spread_raw`. There has never been a public `Team::home`, so consumer code
  has nothing to fix; grep `home` only if you mirror this crate's internals.
- **The leader's mask is one CPU while a team lives.** A vendor library called
  by the leader directly now sees `{S[0]}` and builds a one-thread team.
  `TeamExec::external` is the only call that widens it: the mask becomes `S`
  for the call and `{S[0]}` again after it, two `sched_setaffinity` calls
  (about 2.3 µs on broccoli) per call. `Exec::external` is unchanged.
- **`Pool::into_team` pins the calling thread** (#46). The thread that calls it
  stays on `{S[0]}` until the `Team` is dropped or turned into its pool with
  `Team::into_pool`, also between tokens and on unwind: `pin::TeamPin`, a field
  of the `Team`, holds the pin and gives `S` back. A `Team` driven by
  `fork_sized`, `for_ranges` or `broadcast` without a team scope is therefore
  placed for its whole life; in 0.4.0 the leader got `S` back at the end of the
  acknowledgement scope and the team ran in the #33 slow mode. A token minted
  on another thread has an unplaced leader, and a `Team` dropped on another
  thread restores nothing there.

### Added

- `Exec::fork_sized_slots(&shares, &mut slots, f)` (#37): `fork_sized` where
  child `i` also gets an exclusive `&mut slots[i]`, without a lock, allocating
  nothing when warm. A slot count that differs from the share count is the new
  `Error::SlotsMismatch`.
- `TeamExec::external(f)` (#45): the widening call above.

### Unchanged

- A team of one (a serial token, budget one) still runs inline and touches no
  pool.
- A mask with fewer CPUs than participants still pins nobody, and
  `Pool::pin_skips()` counts the scope; nothing wraps.
- `PoolBuilder::pin_participants(false)` still pins nothing.

### Notes

- #43 (a leader home kept on the `Team` and a nudge onto it before every
  section) **landed but was never measured**: the reporter's re-run is on the
  commit before it, and the first nodes of the same model did not reproduce #33
  on 0.4.0 either, so no run has measured #43 either way. #45 removed it in
  favour of the scope- and team-held pin.
- The runs, medians and probed fields for the scope- and team-held pin are in
  [`docs/design/placement.md`](docs/design/placement.md).
- Documentation only: #40 and #41 state what the placement and waiting code
  does.

## Verification

Checks behind the 0.7.0 entry:

- `Cargo.toml` and `Cargo.lock` both say `0.7.0`.
- This entry is documentation only; no Rust code changed in this commit.
- The pre-push checklist in `AGENTS.md` is the gate for the code.
- Not verified: pinning on a multi-node host (see **Changed**), and no `v0.6.1` or `v0.7.0` tag exists yet, so the
  compare links below resolve once the release is tagged.

[Unreleased]: https://github.com/tensor4all/threadteam-rs/compare/v0.7.6...HEAD
[0.7.6]: https://github.com/tensor4all/threadteam-rs/compare/v0.7.5...v0.7.6
[0.7.5]: https://github.com/tensor4all/threadteam-rs/compare/v0.7.4...v0.7.5
[0.7.4]: https://github.com/tensor4all/threadteam-rs/compare/v0.7.3...v0.7.4
[0.7.3]: https://github.com/tensor4all/threadteam-rs/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/tensor4all/threadteam-rs/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/tensor4all/threadteam-rs/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/tensor4all/threadteam-rs/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/tensor4all/threadteam-rs/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/tensor4all/threadteam-rs/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/tensor4all/threadteam-rs/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/tensor4all/threadteam-rs/releases/tag/v0.5.0
