# Exclusive Rayon CPU-set hand-off (#79)

`TeamExec::external_rayon_on_current_set` opts in on Linux with the `rayon` feature. The caller must already have secured an exclusive CPU set for the region and set its own affinity mask to that set, with exactly one CPU per participant. On `develop`, threadteam reserves worker slots, not CPUs: the caller must keep unrelated work off the set and leave unreserved shared-pool workers able to run on other CPUs. There is no lease allocator or change to shared-pool placement; `Exec::external_rayon` keeps its existing behavior.

Only scoped Rayon work is supported. Wait for the callback and all its scoped Rayon work to finish before parking or shutting down Rayon workers. An empty local deque is not a drain barrier: another worker may still be running work that needs its peers. Detached work (`rayon::spawn`), including `rayon::broadcast` called from a detached job, is unsupported. Parking before work drains can deadlock a broadcast waiting for workers that have already parked.

The team waits at a cancellation-aware section barrier. Each hand-off starts a scoped Rayon pool with one separate worker pinned to each CPU; the workers exit and are joined before that barrier releases the team, including on unwind. There is no pool cache: this measures the ownership protocol without committing to cache lifetime or eviction rules.
