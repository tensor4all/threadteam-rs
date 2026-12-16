# Separate Rayon threads with an exclusive CPU-set hand-off

Design note for [threadteam-rs#79](https://github.com/tensor4all/threadteam-rs/issues/79), written as input to the
own-threads decision of [#20](https://github.com/tensor4all/threadteam-rs/issues/20). Written 2026-12-16 against
`main` at `b94ede9` (0.7.1). Nothing here is implemented, and nothing here changes the decision recorded in
[`substrate-decision.md`](substrate-decision.md) (keep the Rayon substrate on `main`).

This note took no measurement. Every number is quoted from #79, which calls its own numbers a diagnostic probe,
not the gated protocol. Anything that #79 lists as unmeasured is marked **not measured** here.

The file name is not `own-threads.md` on purpose: #20 keeps `docs/design/own-threads.md` on `develop`, and this
note must not collide with it if `develop` is ever merged.

## 1. Where `main` is today

`Exec::external(f)` (`src/exec.rs`) enters the pool's own Rayon pool through `sched::enter`, which calls
`pool.inner().install(f)` from a plain thread and `submit_wait` from a worker of another pool (#89). That Rayon pool
is as wide as the **pool**. `f` receives the token's **budget**.

- A library that honours the width it is given (faer `Par::rayon(width)`, `OMP_NUM_THREADS`, a vendor
  `set_num_threads`) stays inside the budget.
- Plain Rayon code inside `f` (`par_iter`, `rayon::join`, `rayon::broadcast`) runs on all `pool.width` workers.
  A budget-2 token on an 8-wide pool runs 8-way. Budget conservation holds only by convention. The doc comment
  of `Exec::external` says so since 0.7, and the test
  `tests/parallel.rs::external_does_not_narrow_rayon_to_the_budget` pins that behaviour down.
- Team members are Rayon workers. `external` lends them: each restores its own mask before it serves Rayon jobs
  and re-pins at the next root team scope. Binding therefore changes every time a team hands over to Rayon.

#79 reproduced this on `develop`'s `external_rayon`, which has the same shape (a private Rayon pool of
`pool.width`): with budget 2 on an 8-wide pool, `rayon::current_num_threads()` inside `f` is 8.

### Measurements quoted from #79

Conditions, as #79 states them: threadteam `develop` at `41370f3` with the `rayon` feature, rayon-core 1.13.0,
rustc 1.99.1, release build; Apple M2 (4P+4E), macOS, **so no pinning**; load average about 3;
`Pool::builder().threads(8)`; 2000 timed calls per cell after 200 warm-up calls; two runs that agreed within
noise. Time per call in µs, median (p90). `noop`: `f` returns `rayon::current_num_threads()`. `broadcast`: `f`
runs `rayon::broadcast` over all workers.

| arm | width | noop | broadcast |
|---|---|---|---|
| D: `team` acquisition + one empty section (floor for B) | 2 / 4 / 8 | 1.2 / 1.2 / 4.1 | — |
| A: cached separate Rayon pool (`develop`'s `external_rayon`, always width 8) | 2 | 8.0 (13.6) | 22.0 (35.2) |
| | 4 | 7.6 (11.5) | 21.1 (34.1) |
| | 8 | 5.1 (5.7) | 20.2 (35.0) |
| B: the team's threads lent as a per-call Rayon pool | 2 | 3.5 (3.8) | 4.2 (4.5) |
| | 4 | 5.8 (12.2) | 6.6 (8.4) |
| | 8 | 18.6 (24.1) | 23.0 (29.0) |
| C: fresh Rayon pool (new OS threads) per call | 2 | 22.2 (39.8) | 22.9 (41.9) |
| | 4 | 38.8 (61.7) | 54.6 (89.7) |
| | 8 | 86.3 (112.7) | 107.0 (138.1) |

What these numbers can and cannot carry:

- Arm A is the Rayon half of the proposal **without pinning and without the park job**. #79 reads most of its cost
  as waking sleeping Rayon workers.
- The proposal itself (A + pinning + park job) is **not measured**. That the park job cuts A's cost is a
  hypothesis.
- Nothing was measured on Linux, with pinning, or on a quiet host. The hand-over latency on Linux and the Rayon
  idle tail are **not measured**.

## 2. The proposal: one runtime per CPU set at a time

A token owns a CPU set `S` with `|S| = budget`. At any moment exactly one runtime runs on `S`. To switch, the
running runtime goes to sleep on a futex (no spinning) and the next one is woken.

| runtime | threads | binding on `S` | who owns `S` while it runs | how it stops |
|---|---|---|---|---|
| threadteam team | own `std::thread`s (the reserve and lease of `develop`, #16); leader + `|S| - 1` members | `S[k]` 1:1, set once when the thread joins the reserve | the team, between hand-overs | members sleep on `team_park`; the leader blocks in the hand-over call |
| Rayon | a **separate** Rayon pool, cached per CPU set, width `|S|` | set once in `start_handler`, never re-pinned; its policy (1:1, or the whole mask `S`) is chosen independently of the team's | the Rayon pool, for the duration of `external_rayon`'s `install` | every worker runs a park job and sleeps on `rayon_park` |
| vendor OpenMP (BLAS) | the vendor's own pool | the caller's mask is `S` for the call, as `TeamExec::external` / `pin::widened` does today | the vendor runtime, for the call | the call returns; the vendor's own idle policy after that is outside threadteam (see §4.5) |

Ownership rule: at most one of the three is **runnable** on `S`. The other two are asleep on a futex that
threadteam owns (team, Rayon) or are not running at all (OpenMP outside the call). "Asleep" means blocked in the
kernel, not spinning and not yielding.

### 2.1 Hand-over `team → Rayon → team` (`external_rayon(f)`)

Two futex words per CPU set, each a generation counter so that a wake can never be lost (a sleeper waits on the
value it read, and a waker bumps the value before waking):

- `team_park`: the team members sleep here while another runtime owns `S`.
- `rayon_park`: the Rayon workers of `pool_for(S)` sleep here between calls.

Plus one counter `acks` and one futex for the leader to wait on it.

1. **Team to sleep.** The leader publishes "park" to its members. Each member stores its acknowledgement and calls
   `futex_wait(team_park, g)`. No spin phase: the next runtime needs these CPUs now.
2. **Wake Rayon.** `rayon_park.release()`: bump the generation and `futex_wake(all)`. The Rayon workers parked by
   the previous call return from their park job (step 4 of that call) and become ordinary idle Rayon workers.
   On the first call the pool is created here instead, and its workers pin themselves in `start_handler`.
3. **Run `f`.** `pool_for(S).install(f)`. The leader sleeps inside `install`; Rayon worker 0 runs on `S[0]`.
   `rayon::current_num_threads()` inside `f` is `|S|`.
4. **Park Rayon.** `pool.spawn_broadcast(|_| { ack(); rayon_park.wait(g) })`: every worker acknowledges and parks
   on **our** futex.
5. **Wait for `|S|` acks.** The leader sleeps until `acks == |S|`. From here no Rayon worker of this pool is
   runnable.
6. **Wake the team.** Bump `team_park` and `futex_wake(all)`. The leader returns `f`'s result.

Why step 4 also covers work that `f` detached (`rayon::spawn`), as #79 read it in rayon-core 1.13.0:
`find_work` (`registry.rs:833`) takes the worker's own local deque first, then its own broadcast queue, then
steals, then the injector. A `rayon::spawn` on a worker pushes to that worker's local deque (`inject_or_push`,
`registry.rs:414`), and `f` runs inside `install`, so every detached job lands on some worker's local deque. Each
worker therefore drains its own deque, detached jobs and their spawns included, before it runs the park job. A
`rayon::scope` wrapper is not needed and would not catch `rayon::spawn` anyway.

Costs of this reading:

- **Serialized drain.** The broadcast queue comes before stealing, so a worker with an empty deque parks without
  helping the others. A long tail of detached jobs drains on the worker that queued it. Correct, only slower.
- **Rayon's "do not block inside a job" rule is broken** by the park job. It is safe only because the pool is
  used by `external_rayon` alone. The cached pool must never be reachable from anything else.
- The reading rests on rayon-core internals that are not API. A rayon-core upgrade must re-check it (§5,
  stage 2 gate).

### 2.2 State machine per CPU set

```
             external_rayon(f)                                 f returned (or unwound)
  ┌──────┐  step 1: members acked   ┌─────────────┐ step 2-3  ┌───────────┐ step 4  ┌──────────┐
  │ Team │ ───────────────────────▶ │ TeamParked  │ ────────▶ │ RayonRuns │ ──────▶ │ Draining │
  └──────┘                          └─────────────┘           └───────────┘         └──────────┘
     ▲                                                                                   │
     │ step 6: team_park bumped                    step 5: acks == |S|                   │
     └──────────────────────────────────────── ┌─────────────┐ ◀─────────────────────────┘
                                               │ RayonParked │
                                               └─────────────┘
  Team ──TeamExec::external(f)──▶ VendorRuns (caller mask = S, members asleep) ──return/unwind──▶ Team
```

| state | runnable on `S` | asleep | entered by | left by |
|---|---|---|---|---|
| `Team` | leader + members | Rayon workers on `rayon_park` (or no pool yet) | step 6, or scope start | a hand-over call |
| `TeamParked` | leader only (about to enter `install`) | members on `team_park`, Rayon on `rayon_park` | step 1 | step 2 |
| `RayonRuns` | Rayon workers (`f` and its jobs) | leader inside `install`, members | step 3 | `f` returns or unwinds |
| `Draining` | Rayon workers finishing their local deques | leader on the ack futex, members | step 4 | `acks == |S|` |
| `RayonParked` | leader only | members, Rayon on `rayon_park` | step 5 | step 6 |
| `VendorRuns` | the caller with mask `S`, the vendor's threads | members on `team_park` | `TeamExec::external` | return or unwind (mask restored by guard) |

Invariant to check in tests: in every state, the number of threads that are runnable and pinned into `S` is at
most `|S|` (the leader inside `install` and the ack wait is blocked, not runnable).

## 3. What this changes against `main`

- **Width.** The Rayon width inside `f` equals the budget, so goal 6 of [`placement.md`](placement.md) holds for
  plain Rayon code too, not only for libraries that read the width.
- **Pinning.** Every thread's pin is static. No mask restore and re-pin per hand-over.
- **Team availability.** Teams are own threads, so a busy Rayon pool can never cause `Refused::Unavailable`.
- **Waiting.** One owner of the wait policy per thread set: `waiting.md`'s staged waits for the team, `rayon_park`
  for Rayon between calls, Rayon's own idle policy only inside a call.
- **Binding.** Rayon's binding can differ from the team's (1:1, or the whole mask `S`).

## 4. Pitfalls

### 4.1 Reentrancy

- **`external_rayon` from inside `f` on the same `S`.** The caller is a worker of `pool_for(S)`. Steps 1-6 would
  park the very pool the caller runs on: step 4's broadcast would wait for the caller's own ack while the caller
  waits in step 5, a deadlock. Rule: a call from a worker of `pool_for(S)` runs `f` inline on the current pool
  (it already has width `|S|`), as `sched::enter` does today for `in_pool`.
- **`external_rayon` from inside `f` on a subset `S' ⊂ S`** (a `fork` child minted inside `f`). Both pools would be
  runnable on `S'` at once. Rule: inside `RayonRuns` no second runtime may be started on any part of `S`; the
  nested call runs inline, or is refused. Which of the two is an open question (§6).
- **Team sections from inside `f`.** `TeamExec::external` already makes the team unreachable from its closure
  (the `compile_fail` doctest on `TeamExec::external`); `external_rayon` must keep that property, because the
  members are asleep on `team_park` and a section would wait for them forever.
- **A cross-pool `install` from inside `f`** into some other Rayon pool waits inside Rayon and runs `pool_for(S)`'s
  jobs on the caller's stack meanwhile; #89's stack growth applies unchanged. Keep `submit_wait` for that path.

### 4.2 Nested `external`

- Vendor OpenMP inside `f` (BLAS called from a Rayon job): the vendor starts its own threads on the job's mask.
  With 1:1 Rayon binding that mask is one CPU, so the vendor runs single-threaded or oversubscribes one CPU,
  depending on the vendor. With whole-mask binding, `|S|` Rayon workers each start a vendor team of `|S|`:
  `|S|²` runnable threads on `S`. Either the Rayon binding is chosen per call, or `f` must tell its BLAS to run
  serially. The note does not pick; it is an open question (§6).
- `Exec::external` / `external_rayon` inside a vendor callback: same as §4.1, the call must run inline.
- Nesting depth is not limited by construction: each level must check "is some runtime already running on this
  `S`" from a per-thread marker, not from the call stack.

### 4.3 Panic and abort

- **Panic in `f`.** `install` re-raises it on the leader. Steps 4-6 must run anyway, from a drop guard, before the
  panic propagates; otherwise the Rayon workers stay awake and the team stays asleep. The guard order is: park
  Rayon, wait for acks, wake team, then resume unwinding.
- **Panic in a detached job.** Rayon calls the pool's `panic_handler`, and **aborts the process** if there is none.
  The pool built by `pool_for(S)` must install a `panic_handler` that records the payload so that it can be
  re-raised after step 5, or the contract must say detached panics abort. Open question (§6).
- **Panic in the park job.** The park job only acknowledges and waits; it must not allocate or call user code, so
  it cannot panic except through a poisoned futex wrapper. Ack before wait, so a lost ack is impossible.
- **Mask restore.** Team and Rayon threads never change their own mask after creation, so there is nothing to
  restore on them. The only widened mask is the caller's in `VendorRuns`; `pin::widened` already restores it from a
  guard on unwind. On abort nothing is restored, and nothing needs to be: the process is gone.
- **`Pool` drop.** It must release `rayon_park` before it drops the cached Rayon pools; a Rayon pool dropped with
  its workers parked on our futex never terminates its workers. The team members must likewise be released from
  `team_park` before they are joined.

### 4.4 Users of the global Rayon pool

- `rayon::spawn`, `par_iter` or `rayon::join` from a `std::thread` created inside `f` goes to Rayon's **global**
  pool, which is outside `S`, outside the budget and outside the ack wait. That breaks goal 3 of `placement.md`
  ("the global Rayon pool is never reached implicitly"). It must be in the contract; it cannot be prevented.
- A library that builds the global pool itself (`ThreadPoolBuilder::build_global`) or keeps its own pool handle is
  equally outside. Detection: only by a test that counts `rayon::current_num_threads()` from a plain thread, or by
  `tracking` asserting that the global registry was never initialised; neither is cheap in release builds.
- The cached `pool_for(S)` must not be exposed: anything else that installs into it would meet a parked worker and
  wait forever.

### 4.5 Blocking calls

- **Detached work that waits for something after `f` returns** (a channel fed by the caller, a mutex the caller
  holds) never finishes draining: the worker never reaches the park job, step 5 never completes, and the
  caller blocks forever. Contract: work that `f` detaches must finish without input from after `f` returns.
- **A blocking syscall in `f`** leaves a CPU of `S` idle; nothing else may use it, by design. This is the cost of
  exclusivity, not a bug.
- **The ack wait and `team_park` have no timeout.** A missing ack is a hang, not an error. A debug-build watchdog
  that reports the state (§2.2) after a timeout is cheap and should come with the first prototype.
- **Rayon's idle tail.** An idle Rayon worker yields 33 times (`thread::yield_now`, `sleep/mod.rs:56`,
  `ROUNDS_UNTIL_SLEEPY = 32`) before it sleeps, and the count cannot be changed. With the park job a worker parks
  instead of idling, so the tail only appears inside a call, between jobs. Without the park job the tail
  competes with the woken team. Its length on Linux with pinning is **not measured**.
- **Vendor OpenMP's idle spin** after `VendorRuns` (libgomp `GOMP_SPINCOUNT`, MKL/OpenBLAS equivalents) competes
  with the woken team in the same way. Outside threadteam; the contract can only name it.

## 5. Staged migration

Each stage has an exit gate. A performance gate is only valid together with its measurement conditions; a number
without them is not a pass.

**Common measurement conditions** for every performance gate below: a quiet Linux host (broccoli or primerose,
the host and its CPU model named in the result), load average below 0.5 for the whole run, pinning on, release
build, rustc and rayon-core versions recorded, the threadteam commit recorded, 200 warm-up and 2000 timed calls
per cell, median and p90 reported, at least two runs on different days whose medians agree within 10 %, widths
2, 4, 8 and the host's full width. Cells: `noop` and `broadcast` as in #79, plus one consumer kernel named in #20.

| stage | branch | what it does | exit gate |
|---|---|---|---|
| 0 | `main` | Document the gap. **Done**: `Exec::external`'s doc comment states that plain Rayon code runs at pool width, and a test pins it. | — |
| 1 | scratch probe, not merged | Measure the hand-over on Linux with pinning, arms A (no park job) and A + park job, plus the Rayon idle tail without the park job. | Numbers under the common conditions, committed as CSV next to `waiting-data/`. Gate to go on: A + park job's median round trip at widths 2-4 is at most arm A's on the same host, and at most `T_switch` (a bound #20 picks, see §6). If A + park job is not faster than A, stop and report. |
| 2 | `develop` (#16) | Prototype `external_rayon` with the protocol of §2.1, the reentrancy rules of §4.1, the panic guard of §4.3, `Pool` drop order, the debug watchdog. | Tests: width inside `f` equals budget; detached jobs drained before return; panic in `f` leaves team usable; nested call on same and on subset `S` does not deadlock; `Pool` drop terminates every thread; the rayon-core version is pinned and the `find_work` order re-checked by a test that fails if a detached job outlives the call; `team_park`, `rayon_park` and the ack wait each have a loom model in `tests/loom_park.rs` (AGENTS.md: a new wait or wake path gets its own model). Performance: stage 1's gate holds for the prototype under the same conditions. |
| 3 | `develop` | Run one consumer that uses plain Rayon inside `external` (named in #20) against `main` at equal budget. | Under the common conditions, the consumer is not slower than `main` by more than the run-to-run spread at any width, and its oversubscription on `main` (runnable threads > budget) is shown. This is the measurement `substrate-decision.md` §3 asks for before reopening #20. |
| 4 | decision in #20 | Ship the own-threads line as the next minor version, or keep `main` on Rayon and close #79 with the numbers. | Maintainer decision. Not this note's. |

Alternative B of #79 (the team's own threads lent as a per-call Rayon registry) stays an optimisation for stage 2
or later if hand-over latency matters. It was the cheapest arm at widths 2-4 on the M2, but it needs a per-call
registry allocation and an `unsafe` lifetime erasure, it leaves Rayon thread-locals on our threads, its binding
cannot differ from the team's, and it is impossible on `main`, where members already are Rayon workers
(`ThreadBuilder::run` on a Rayon worker trips `assert!(t.get().is_null())` in `WorkerThread::set_current`,
`registry.rs:710`).

## 6. Open questions for #20

- What is `T_switch`, the hand-over round trip (team → Rayon → team, `f` = noop) that the own-threads line must
  meet at widths 2-4 on Linux with pinning? Absolute, or relative to arm D's floor?
- Concurrent `external_rayon` from `fork` children on disjoint CPU sets: one cached Rayon pool per CPU set. What is
  the key (the exact CPU list, or the token's slot range) and the LRU cap? What happens to a parked pool that is
  evicted while another child is between steps 2 and 5?
- The leader sleeps during `install`, so `S[0]` goes to Rayon worker 0. Does that agree with the leader pinning rule
  (`placement.md`, "Participant placement", #52), or must the leader run `f` itself?
- A nested `external_rayon` on a subset of a running `S` (§4.1): run inline or refuse?
- Rayon binding: 1:1 or whole mask `S`, and is it a per-pool choice or a per-call one, given the vendor-OpenMP
  nesting of §4.2?
- Panics in detached jobs: catch and re-raise after the drain, or abort as Rayon does by default?
- Is relying on rayon-core's `find_work` order (not API) acceptable, with a pinned rayon-core version and a test
  that fails if the order changes? Or must the drain be explicit?
- Is there a consumer today that runs plain Rayon (not a width-honouring library) inside `external`? If none,
  stage 3 has no subject and the gap stays documented only.
- Does this presuppose `develop`'s own-threads line, or could the Rayon half (separate pool per CPU set, park job)
  land on `main` while members stay Rayon workers? #79 assumes the former.
