# Exclusive Rayon CPU-set hand-off (#79)

A region must hold an exclusive CPU-set lease before handing it to Rayon. On `develop`, reserving a team reserves worker slots, not CPUs: unrelated roots and unreserved workers can still run on overlapping masks. A hand-off needs a placement boundary that excludes overlapping work while allowing the shared pool to make progress on the remaining CPUs.

Only scoped Rayon work is supported by the proposed hand-off. Park Rayon workers only after all Rayon work for the region has drained, then return the CPU set to the team. Detached work (`rayon::spawn`) is unsupported, including a detached job calling `rayon::broadcast`: parking workers while that job can still run may deadlock because the broadcast waits for peers that have already parked.
