<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tensor4all/tensor4all-meta/main/branding/threadteam/svg/threadteam-wordmark-dark.svg">
  <img alt="threadteam" src="https://raw.githubusercontent.com/tensor4all/tensor4all-meta/main/branding/threadteam/svg/threadteam-wordmark.svg" height="64">
</picture>

# threadteam

OpenMP-style thread teams and CPU placement for HPC code in Rust. `threadteam`
gives a numerical library or application the controls that OpenMP gives C and
Fortran code: teams whose participants run at the same time and meet at
barriers, participant pinning inside the process's CPU set, libgomp-style
spin / yield / sleep waits, and a per-call parallel width chosen from measured
dispatch costs. All of it sits behind one splittable token: kernels take an
`Exec` and split it, the token's owner decides how many threads run and where,
and no scheduler type appears in any public signature.

`threadteam` does not depend on any particular application stack. It is the
CPU execution layer of the tensor4all stack (strided-rs, tcontract-rs,
cpueinsum-rs, tlinalg-rs and tenferro-rs), which is where its design and
measurements come from, and it is meant for any Rust code that needs explicit
control over its threads.

Design records: [`docs/design/placement.md`](docs/design/placement.md) (the token),
[`docs/design/waiting.md`](docs/design/waiting.md) (how the workers wait).

The workers belong to a private Rayon pool per `Pool`. A pool with the default
thread settings keeps its Rayon pool in a process-wide cache when it is
dropped, and the next pool of the same width takes it, so a pool built per call
(faer's `with_team`) reuses running threads instead of starting new ones.

## Usage

```rust
use std::sync::atomic::{AtomicUsize, Ordering};
use threadteam::{Exec, Pool};

// The owner builds a pool once and keeps it.
let pool = Pool::builder().threads(4).build()?;

// Per call, the owner mints a token for `budget` slots of the pool.
let mut exec = Exec::new(&pool, 4)?;

// Several phases in sequence: reborrow, because entries consume the token.
let total = AtomicUsize::new(0);
exec.reborrow().for_ranges(1000, 64.try_into().unwrap(), |r| {
    total.fetch_add(r.len(), Ordering::Relaxed);
});

// Independent parts: each job gets a child token with its share of the slots.
exec.fork(2, |_job, child| {
    let _ = child.budget();
});
# Ok::<(), threadteam::Error>(())
```

`Exec::serial()` needs no pool and runs everything inline.

## Intended consumer pattern

The owner of the CPU resources (an engine, a contraction resource bundle) holds
a `threadteam::Pool` and mints `Exec::new(&pool, budget)` for each call, passing
the token to kernels by value. Kernels never store a token and never mint one.

## API

| Item | Role |
| --- | --- |
| `Pool`, `PoolBuilder` | fixed set of workers; `threads`, `thread_name`, `stack_size` (default 16 MiB, sized for recursive LU), `on_start`, `build` |
| `Exec::new(&pool, budget)` | mint a token; the only clamp (to the pool width); `budget == 0` is an error |
| `Exec::serial()` | the calling thread only; `const` |
| `Exec::budget`, `is_serial` | inspect the token (`is_serial` means budget 1) |
| `Exec::reborrow(&mut self)` | same pool and budget while the parent is exclusively borrowed |
| `Exec::limit(max)` | narrow to `min(budget, max)` |
| `Exec::fork(jobs, f)` | `min(jobs, budget)` tasks; shares differ by at most one and sum to the budget; job `i` gets a child token |
| `Exec::fork_sized(&shares, f)` | one child per share, child `i` gets a token of exactly `shares[i]` slots; shares sum to at most the budget (`Err(Error::SharesExceedBudget)` otherwise, never clamped; a zero share is `Err(Error::ZeroBudget)`); leftover slots stay idle and return to the parent after the join; `fork` is its even special case |
| `Exec::fork_sized_slots(&shares, &mut slots, f)` | `fork_sized` where child `i` also gets exclusive `&mut slots[i]` (no lock, so a warm call allocates nothing beyond the one job a worker of another pool submits and the amortized blocks of Rayon's job queue); each child derives its own `&mut slots[i]` from its index right before its callback, exclusive because each index is dispatched exactly once, and the borrow of `slots` ends at the join; a slot count differing from the share count is `Err(Error::SlotsMismatch)`; after a child panic is re-raised every slot holds a valid `S` the caller can use (the panicking child's slot as it left it) |
| `Exec::for_ranges(len, grain, f)` | at most `budget` tasks, ranges of at least `grain` except possibly the last |
| `Exec::broadcast(f)` | `f(i)` for `i in 0..budget`, all concurrent, or `Err(Refused)` |
| `Exec::can_broadcast()` | non-consuming: true exactly when `broadcast` would not refuse right now; ask before building an expensive setup |
| `Exec::carries_team()` | true when the token has team authority (minted by a `Team` or a child of one); `team()` then returns the carried team without acquisition, so a consumer that wants a `TeamExec` asks this and keeps `external` for plain tokens |
| `Exec::team(f)` / `team_with(over, f)` | reserve `budget - 1` awake pool members for a scope and run barrier-bearing sections through `TeamExec` (`run`, `run_with`, `split`, `fork`, `reborrow`), or `Err(Refused::Unavailable)`; see the design record |
| `Pool::into_team(width)` -> `Team` (owns the pool; `IntoTeamError` gives it back), `Team::exec(budget)` / `try_exec`, `Team::exec_mut(budget)`, `Team::pool`, `Team::into_pool` | persistent reservation for an engine that owns its pool (`Pool` is not `Clone`); minted tokens are ordinary `Exec`s whose `fork`, `for_ranges`, `broadcast`, `team` dispatch on the reserved members; one leader at a time (`exec` blocks, `try_exec` -> `Refused::Busy`; `exec_mut(&mut self)` is serialized by the borrow, takes no gate and defers the root setup to its first parallel entry, so a token that only prices and runs inline does no leadership work); idle members park while reserved |
| `PoolBuilder::qos(Qos)`, `raise_current_thread_qos(Qos)` | worker QoS on macOS (default `UserInitiated`); raise the leading thread without ever lowering it |
| `PoolBuilder::idle_spin`, `idle_runs_rayon`, `acquire_timeout`; `Pool::release_idle` | waiting policy of idle team members (an idle member returns to Rayon after `idle_spin` or the spin budget, whichever comes first) |
| `PoolBuilder::spin_polls`, `Pool::spin_polls` | spin budget of every team wait, in polls (the shape of libgomp's `GOMP_SPINCOUNT`): a reserved member waiting for work, the leader in a join and a participant in a barrier spin that many polls, yield a few times, then sleep until woken; throttled to 100 polls when the root scope is oversubscribed (more participants than CPUs in the caller's mask). No wait reads a clock or detects descheduling ([`docs/design/waiting.md`](docs/design/waiting.md)) |
| `affinity_mask()` -> `Result<Vec<CoreId>, AffinityError>`, `parse_cpu_list(&str)` | the calling thread's CPU affinity mask as ascending OS CPU ids (`sched_getaffinity` on Linux; `AffinityError::Unreadable` when the kernel refuses it, `AffinityError::Unsupported` off Linux); `parse_cpu_list` is the crate's one CPU-list parser and refuses malformed input (`AffinityError::Malformed`), while topology sysfs files keep skipping malformed pieces |
| `Topology` (`detect`, `from_sysfs`, `node_count`, `domain_count`, `socket_count`, `perf_classes`, `perf_class_counts`), `PoolBuilder::topology`, `Pool::topology` | the machine a pool places on, read once from sysfs (plus Apple `hw.nperflevels` / `hw.perflevelN.logicalcpu` for `perf_class_counts` on macOS) or given as a value; a host that reports no performance classes collapses to one class, next to an unplaced region's collapse to one `DomainKey::UNKNOWN` domain |
| `Places`, `PoolBuilder::places`, `Pool::places`; `ProcBind`, `PoolBuilder::proc_bind`, `Pool::proc_bind`, `Exec::proc_bind`; `DomainLevel`, `PoolBuilder::auto_domain`, `Pool::auto_domain` | OpenMP-style places and `proc_bind` per nesting level (default `[Places::Threads]`, `[ProcBind::Auto, ProcBind::Close]`); `Exec::proc_bind` is the clause of one region; children of `fork`, `fork_sized` and `split` inherit the partition their parent's assignment left them (threadteam-rs#88) |
| `TeamExec::reserve(&WorkspaceReq)` -> `WorkspaceReservation` (`ensure`, `run_with`, `split`, `fork`), `TeamExec::has_workspace`, `TeamExec::workspace_member_limit`, `Workspace` (`member_scratch`, `place`, `domain_panel`), `DomainPanel`, `WorkspaceError`, `Team::workspace_stats` / `set_workspace_limit` / `clear_workspace`, `PoolBuilder::workspace_limit`, `Topology::l2_bytes` / `with_l2_bytes` | the team workspace (threadteam-rs#103): per-member scratch slots and per-domain panels of fresh OS pages, grown on the user's own thread after its pin so the first write decides the page's node; uninitialised, grow-only, bounded (default `max(100 MiB, 2 × Σ L3 of the pool's topology domains + 2 × width × L2)`), clearable, observable. `reserve` is a leader-only check (no workspace pages allocated, no dispatch; level metadata is allocated lazily on first use); `ensure` runs that same grow phase ahead of time without dispatching or allocating on a warm reservation; otherwise the first section of a reservation whose entries are too small starts with the grow phase closed by one barrier, and a warm section allocates and dispatches nothing extra. A plain `Pool` token has no workspace (`NoWorkspace`): `has_workspace` reports whether `reserve` can avoid it, and the caller keeps its own storage. `workspace_member_limit` is the `per_member` size that every participant can hold at once under the cap (the cap over the team's width, in whole pages), so a caller can choose its storage from sizes before it reserves |
| `Exec::places`, `place`, `domains`, `domain_index`; the same on `TeamExec`; `ParticipantPlace`, `NodeKey`, `DomainKey`, `PerfClass` | the per-participant map of a region: where each participant is pinned (node, domain, rank and width in its domain, and `PerfClass`) and the region's domains in order of first appearance; the same lookup a root scope pins by, cached in the pool so a warm read of a fresh token allocates nothing; a region placed nowhere (including off Linux) reports one `DomainKey::UNKNOWN` domain with `PerfClass::UNKNOWN`, next to the single-class collapse of a host that reports no performance classes |
| `PoolBuilder::proc_bind(&[..])` (level 0), `Pool::pin_skips()` | placement of the participants of a root team scope inside the calling thread's affinity set `S` (Linux; **on by default**, a first entry of `ProcBind::Unpinned` turns it off per pool, and an `Exec::proc_bind` clause other than `Unpinned` pins its own scope even then): the leader is pinned to `S[0]` in exactly two cases, (1) **for the life of a root team scope** of a plain pool token (`Exec::team`: one `sched_setaffinity` at entry, one at exit, also on unwind) and (2) **for the life of a `Team` token**, from the first outermost entry (an `Exec::team` scope, or `fork` / `for_ranges` / `broadcast` without a scope) until the token drops (one `sched_setaffinity` each way; the entries in between read the mask, find `{S[0]}` and skip both calls), and keeps its own mask `S` everywhere else; member `k` (participant `k >= 1`) pins itself onto its own CPU of `S` other than `S[0]` (a CPU of the place that `proc_bind` assigns it over `S`, cut by `PoolBuilder::places`; a place is filled in ascending CPU order, one participant per CPU: with the default `[Auto, Close]` over one-CPU places a team that fits one NUMA node stays on it and a wider one is spread; `Exec::proc_bind` overrides the clause for one region, an explicit `Places::List` is honoured, and `Primary` pins like `Close` from the leader's place), and a member restores its own mask before it returns to Rayon or serves foreign work. **Nothing wraps or stacks**: when `S`, or a place, has fewer CPUs than its participants nobody is placed and `Pool::pin_skips()` counts the scope. The members' placement belongs to the team and the leader's pin to one scope, or to one team token: the tokens of the thread that called `Pool::into_team` run `fork_sized`, `for_ranges`, ... with every participant on its own CPU without a team scope, and that thread keeps its own mask between tokens, so `into_team` returns without changing it and a thread or a vendor pool started there gets all of `S`; while a token lives the leader stays on `{S[0]}` between its sections, so a vendor pool built from that thread during that time needs `TeamExec::external` (or the token dropped first); a token used on another thread places that thread only, for the sections it dispatches, and only inside the mask that thread has. A vendor library creates its thread team from the calling thread and a one-CPU caller would confine the whole provider team, so the leader calls it through `TeamExec::external`, which sets its mask to `S` for the call and back to `{S[0]}` after (two `sched_setaffinity` calls per call, about 2.3 µs on broccoli, paid every call); a member uses `Exec::external` (which restores the member's mask first). The mask only says where a provider's threads may run, not how many it starts: that is `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` (see tenferro-rs `PERFORMANCE_TIPS.md`). The NUMA effect of the placement is not verified on this project's hosts (all one NUMA node). For tensor4all/faer#107 and the evo2 cross-L3 stall; give each team its own CPU set (`taskset -c`), there is no CPU allocator |
| `DispatchCosts`, `WidthCosts`, `PoolBuilder::dispatch_costs`, `Exec::dispatch_cost(width)`, `TeamExec::dispatch_cost(width)` | cost of one parallel section per kind of token (team, in pool, outside), steady state; one row per `HostClass` (`HostClass::detect()`, keyed by kernel dispatch: `x86_64-avx512`, `x86_64-avx2`, `x86_64-scalar`, `aarch64-apple`, `aarch64`, `generic`), `DispatchCosts::for_class(class)`; measured rows for `x86_64-avx512` (team anchors at widths 2, 4, 6 and 8) and `aarch64-apple`, a measured Zen2 team row for `x86_64-avx2` (anchors at ten widths from 2 to 64; its plain kinds stay generic), every other class takes the conservative `generic` row (3 / 15 / 40 us at the anchors 2, 4, 6); a row holds measured anchors (`WidthCosts::new`, `WidthCosts::flat`, or `WidthCosts::from_anchors` for measured anchors up to 64 and beyond), interpolates between them and grows linearly above the largest one, so a width above the anchors is never charged the cost of the largest anchor; `DispatchCosts::host_default()` is the detected class's row; `Duration::MAX` when serial; override per pool |
| `TeamExec::allocate_placed(&[PlacedRequest], max_mapped_bytes)` -> `Vec<PlacedBytes>` or `PlacementAllocError` | Linux persistent-Team setup: first-write caller-owned zeroed bytes on consecutive node-local shares in one section, outside the workspace; see [placed buffers](docs/design/placed-buffers.md) |
| `Exec::calibrate_dispatch_costs(budget)`, `CalibrationError` | measures the team row of a running pool from a token (the shipped `team/load10us-minus-10us` probe: back-to-back `for_ranges(w, 1, ..)` calls on a team token at widths 2, 4, 6 up to the token's budget plus the budget, median of 9 batches; a plain token measures on a team token over members it reserves for the call) within a wall-time budget, and installs it once for every team-priced read of the pool (`Pool::dispatch_costs`, and `dispatch_cost` / `pays` / `width_for*` of team tokens, existing ones included, and of `TeamExec`); a plain token's own reads keep the in-pool and outside rows; all or nothing: a value outside `0 < measured <= 10 * default` at any width, a budget too small or exhausted, or no free members install nothing; `Exec::serial()` and a pool built with `PoolBuilder::dispatch_costs` fail without touching the table |
| `pays_at(est, sections, cost)`, `Exec::pays(est, sections, width)`, `Exec::may_pay(est, min_sections)`, `Exec::width_for(est, sections)`, `width_for_by`, `width_profile_by`, `PAYS` | the one rule: parallel iff `est >= PAYS * sections * D(width)`; `may_pay` is the O(1) necessary condition on the row's cached minimum (`false`: no width pays at `min_sections` sections or more; it activates nothing); `width_for` minimises `sections * D(k) + est / k`, returning 1 without a width scan when `may_pay` is false; `width_profile_by` returns that width at every ceiling `1..=budget` in one pass |
| `SplitCost`, `TransferRate`, `Exec::width_for_split(split)`, `Team::width_for_split(split)`, `width_for_split_by` | the width model with the transfer of a section whose shares read data the caller has just written: minimises `sections * D(k) + est / k + moved(k) / rate` with `moved(k) = resident_bytes * (k - 1) / k`, one drain at one aggregate rate per `HostClass` (8 ns/KiB measured on `aarch64-apple`, 43 ns/KiB on `x86_64-avx512` and on every unmeasured class); `resident_bytes: 0` is exactly `width_for`, and the transfer is never part of the pay decision ([`docs/design/thresholds.md`](docs/design/thresholds.md) §3.8) |
| `Exec::external(f)` | enter the pool once and hand the budget as a plain width to an outside library (faer, a vendor BLAS); how it divides the width is that library's concern, and a budget above one enters the pool, which keeps its own width, so plain Rayon inside `f` runs at `pool.width()`, not at the budget (a budget of one runs `f` inline on the caller, where Rayon is ambient; rustdoc of `Exec::external`) |

## Contracts

* **No duplication.** `Exec` is neither `Clone` nor `Copy` (compile-fail
  doctests), and every parallel entry consumes it.
* **Slots are conserved.** Under one root token the number of tasks running at
  once is at most its budget at every nesting depth. A parent waiting for its
  children keeps no slot.
* **Lazy and inline.** A serial token, budget one, or one task runs inline on the
  calling thread and makes no scheduler call, so the process-global Rayon pool is
  never started implicitly.
* **Placement by caller.** For the `fork` variants and `for_ranges` of a plain
  token, and for `external` on any token (a team token's other entries
  dispatch on its reserved members; `team` places as its own docs say, and
  `broadcast` is the exception below): a worker of the target pool runs the work on its own thread (the
  tasks as a join tree in the current scope) without installing. A plain
  thread enters the target pool once and sleeps until the work has finished. A
  worker of another pool submits the work (one allocated job, besides the
  amortized blocks of Rayon's job queue) and blocks without running its own
  pool's jobs until the work has finished, so its stack does not grow with that
  pool's pending jobs; a plain token's `broadcast` (budget above one) is **not**
  covered by that non-stealing wait — it keeps Rayon's stealing wait, which runs
  the caller's own pool's jobs on its stack meanwhile (a `Team` token's
  `broadcast` dispatches on its reserved members instead). **Work submitted from
  a worker of another pool — including via a plain token's `broadcast` — must
  not wait, directly or through another thread (`join`/`scope`/channel), for a
  job of the caller's own pool:** for `fork`, `for_ranges` and `external`, the
  caller runs none of them while it waits, so such a job runs only once another
  worker of that pool is free, and if none becomes free the call never returns;
  a job queued for the waiting worker itself (one of a `broadcast`'s) never runs
  while the call waits, even with other workers free. The same holds across
  pools: while every worker of a pool waits in such calls, that pool runs none
  of its jobs, so pools whose workers all enter each other at once (pool A's
  into B while B's into A) never return. For a plain token's `broadcast`,
  callers on a foreign-pool worker must obey the same precondition and must not
  drive `broadcast`s from queued jobs of another Rayon pool. `PoolBuilder::build`
  on cached (default-settings) workers also runs one internal Rayon `broadcast`
  per build (on Linux, to apply the caller's CPU set): its affinity-reset
  closure never waits on a job of the caller's pool (exempt from the
  callback-deadlock rule), but it still keeps Rayon's stealing wait on a
  foreign-pool worker and is not a steady-state entry, so avoid building default
  pools repeatedly inside another pool's jobs. The crate keeps no ambient thread-local state: the
  one value it stores per thread is the placement record (`pin::PLACED`, a
  non-allocating `Cell`), and nothing else is inherited by work that runs on the
  calling thread.
* **`broadcast`** refuses with `Refused::ForkChild` for a token derived from
  `fork` (through `reborrow` or `limit` too), and with `Refused::CallerInPool`
  when the caller is a worker of the same pool. Roots, and their `reborrow`s and
  `limit`s, are eligible. Callers must handle `Refused` by falling back to a
  barrier-free path. Concurrent broadcasts on one pool queue in the same order on every
  worker (no interleaving); participants are the pool's workers `0..budget`, so
  blocking work of another token on those workers delays the broadcast.
  `can_broadcast` applies the same rule through one private helper, so the two
  cannot disagree.
* **Shutdown.** Dropping a `Pool` ends its team members and waits until they
  left. A pool with a `thread_name`, an `on_start` hook, a `stack_size` or a
  `qos` of its own has dedicated workers, and its drop joins them: when `drop`
  returns, all of them have exited and their thread-local destructors
  (including state created in an `on_start` hook) have run. A pool with the
  default thread settings keeps its idle workers in a process-wide cache keyed
  by width. The next default pool of that width takes them and gives each
  worker the building thread's CPU set. A cached set belongs to one pool at a
  time, and the cache holds at most as many threads as the larger of the
  available parallelism and the widest pool built so far; it joins the oldest
  entries beyond that. A pool dropped from one of its own workers cannot wait
  for itself, so that drop only signals shutdown and returns without joining or
  caching. Without `parallel` there is nothing to join.
* **No scheduler type is public.** There is no constructor from, and no accessor
  returning, a scheduler pool. `scripts/check-no-public-rayon.sh` runs
  `cargo public-api -p threadteam` (when installed) and fails if `rayon::`
  appears in the output.

## Features

| Feature | Effect |
| --- | --- |
| `parallel` (default) | run on a private pool. Without it the same types exist, `PoolBuilder::build` returns a width-1 pool and every entry runs inline |
| `ledger` | test support: `ledger::max_live(root)`, `live`, `installs`, and `Exec::ledger_root`. Records live tasks per root token and the entries that leave the calling thread (an install from a plain thread, a submission from a worker of another pool, a plain token's `broadcast`); compiled out when off |

Consumers assert `ledger::max_live(root) <= budget` in their own tests, and keep
a test binary that runs serial and pooled work and then checks that
`rayon::ThreadPoolBuilder::new().build_global()` still succeeds.

## Upgrading from 0.4 or 0.5.0

The leader of a team is pinned onto `S[0]` for the life of a scope, and for the
life of the `Team` token when one of its sections runs without opening a scope,
where 0.4.0 left its mask whole. Three things to change:

* a vendor call made by the leader goes through `TeamExec::external`, which
  widens the mask to `S` for that call; a direct call inside a share runs on one
  CPU;
* `Pool::leader_moves()` is gone;
* the placement belongs to the team: a whole-team scope decides it and records
  where its members are, while a scope that is not the root token's, or a
  section dispatched without a scope, pins the leader under the mask the calling
  thread has, and keeps it there until the token that entered it ends.

**From 0.6.x:** 0.7.0 removes `PinStrategy`, `pin_strategy`, `pin_participants` (use `proc_bind`; see `CHANGELOG.md`), makes `Topology::detect` report cache sizes, and adds the team workspace (`TeamExec::reserve`). A `Team` retains workspace pages only after a `reserve`, up to its cap.

**From 0.5.0 and 0.5.1:** both pinned the thread that calls `Pool::into_team` onto
`S[0]` until the `Team` was dropped (`pin::TeamPin`, still in 0.5.1), so a vendor thread pool
built there (MKL, OpenBLAS), a plain `std::thread::spawn` and a second `Pool` all
inherited one CPU. Since 0.6.0 that thread keeps its own mask: `into_team` pins
nothing, and the leader is placed when a token of the team first enters a scope
or a section. 0.6.0 took that pin again at every outermost section; 0.6.1
(threadteam-rs#77) holds it until the token drops on the thread that took it. A
vendor library or a plain thread started from the creating thread before it mints
a token is therefore not confined to one CPU.

[`CHANGELOG.md`](CHANGELOG.md) names every removed item, including the internal
ones, and lists the behaviour that did not change.

## Upgrading from 0.1

0.2 still runs entries on a private Rayon pool. The signatures are those of
0.1 plus `PoolBuilder::spin_polls` / `Pool::spin_polls`; the behaviour changes
are:

* **Pool drop and reuse.** A pool with the default thread settings no longer
  joins its workers on drop: after its members left, its Rayon pool goes to a
  process-wide cache, and the next default pool of the same width reuses those
  threads (each worker takes the building thread's CPU set). A pool with a
  `thread_name`, an `on_start` hook, a `stack_size` or a `qos` of its own still
  gets dedicated workers that its drop joins.
* **Waits** follow libgomp (`docs/design/waiting.md`): a bounded spin of
  `spin_polls` polls (by default 300000 on x86-64, 2^21 on aarch64), 16
  yields, then sleep. A reserved member that sleeps stays reserved; an idle
  member returns to Rayon after `idle_spin` or the spin budget, whichever
  comes first.
* **Unchanged:** `idle_runs_rayon` keeps its meaning (an idle member serves
  Rayon jobs while it spins), `external` on a team token still lends the
  members to the pool's Rayon jobs, and `parallel` still pulls Rayon.

## Wait benchmarks

`benches/wait_scenarios.rs` measures how team threads wait, the way callers use them; the design
is in [`docs/design/waiting.md`](docs/design/waiting.md). A change to the waits is judged by running
it on the base and on the head of the change, on a quiet host and on a many-core shared host.

| scenario | a call is | reports |
| --- | --- | --- |
| `sections` | 200 sections of 5, 20 or 50 µs, team held | per call, and the overhead over `sections * work` |
| `gaps` | 10 sections of 5 µs, the caller sleeps 0 / 100 µs / 1 ms / 10 ms between calls | the first section (wake latency) and the call |
| `acquire` | 50 sections of 20 µs: the team held (a token per call), the pool held (members acquired per call), a new pool per call | per call; for a new pool also the total from build to drop |
| `nested` | 100 splits of the team into pairs, each pair one 20 µs section | per call |
| `mint` | one `team.exec(k)` minted and dropped, no section opened, for `k = w` and `k = 1` on the same team | per call (µs); a mint's width term is the difference of the two rows |

`all` (the default) includes `mint`, so a run without `--scenario` emits its rows too, beside the
rows of the other scenarios in the same CSV.

Each scenario runs at width = all CPUs of the affinity set and at three quarters of them, on
threadteam and on a Rayon `scope`; `benches/omp/wait_omp.c` runs `sections` and `gaps` on libgomp
(one `omp parallel` region per section, runtime defaults). `--load K:P` adds `K` child processes,
each busy `P` % of every 10 ms, for the whole run: the stand-in for another user's processes.

```sh
# one checkout, both passes (quiet, then 8 processes at 10 %), rows appended to
# docs/design/waiting-data/<host>.csv
scripts/bench-waits.sh <label>                 # e.g. main-4c73c2b, then the PR head
scripts/bench-waits.sh <label> 64,48 8:10      # explicit widths and load
cargo bench --bench wait_scenarios -- --scenario gaps --widths 8   # one scenario; options in the file header
```

* **evo** (quiet): `scripts/bench-waits.sh <label> "" none` on the base and on the head. The
  acceptance check is that `sections` and `gaps` do not regress.
* **broccoli** (64 CPUs, shared): `taskset -c 0-63 scripts/bench-waits.sh <label> 64,48 8:10` on the
  base and on the head, plus the faer#107 arms of `acquire_probe_107` (tensor4all/faer branch
  `probe/107-acquire-per-call`). The acceptance check is that width 64 under load is no longer
  slow and width 48 does not regress.

To compare two commits on a shared host, `scripts/bench-ab.sh <base-rev> <head-rev> <rounds>
[bench args]` builds both and alternates them, so a drift of other users' load falls on both sides;
`HEAD_VARIANTS='--spin-polls 300000;--own-hold-ms 100'` adds head runs with tuning flags (this
version only), and `OMP=1` runs the libgomp driver in every round with the same scenario, widths,
calls and load (`acquire` is libgomp's held team). The base of the waits change is its bench commit `a3a9320` (the bench on the 0.1.3
waits). Under every threadteam row, a `waits per call` line counts join and barrier sleeps, member
parks and the preemptions waiters saw.

Results are committed as CSV under [`docs/design/waiting-data/`](docs/design/waiting-data/), one
file per host, with the label naming the commit; the summary tables live in `waiting.md`.

## Resident-split benchmark

`benches/resident_split.rs` measures what a team fork pays when its shares read data the leader
has just written (issue #27): a copy split over `k` jobs, disjoint or shared, with the source hot
in the leader's caches or evicted. Run one die at a time and derive the per-host transfer rate
as described in the file header:

```sh
numactl --cpunodebind=0 --membind=0 cargo bench --bench resident_split -- --widths 1,2,4,8 > out.csv
```

## License

Licensed under either of MIT or Apache-2.0 at your option.
