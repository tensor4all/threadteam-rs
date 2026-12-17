# Exclusive Rayon CPU-set hand-off (#79)

A region must hold an exclusive CPU-set lease before handing it to Rayon. On `develop`, reserving a team reserves worker slots, not CPUs: unrelated roots and unreserved workers can still run on overlapping masks. A hand-off needs a placement boundary that excludes overlapping work while allowing the shared pool to make progress on the remaining CPUs.

Only scoped Rayon work is supported by the proposed hand-off. Wait for the callback and all its scoped Rayon work to finish before parking any Rayon worker; return the CPU set to the team only after every Rayon worker has acknowledged the park. An empty local deque is not a drain barrier: another worker may still be running work that needs its peers. Detached work (`rayon::spawn`), including `rayon::broadcast` called from a detached job, is unsupported. Parking before the work drains can deadlock a broadcast waiting for workers that have already parked.
