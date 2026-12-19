# Caller-owned placed buffers (#135)

`TeamExec::allocate_placed` is a Linux setup operation on a persistent Team.
Requests partition the current (possibly inherited) participant map into
consecutive nonempty shares. Every share, including an idle zero-byte share,
needs one known node. Results preserve request order and can outlive the Team.

Before mapping, setup checks coverage, placement, logical and rounded lengths,
and the sum of rounded payload bytes against the caller's cap. Each nonempty
share gets its own anonymous private mapping. The rounded pages are split
among the share's participants by quotient and remainder, with earlier ranks
receiving the extra pages. One section checks each writer's CPU against the
pool topology and issues a volatile zero store per page. There is no section
when there are no pages. The section joins before setup releases its borrows
or drops a mapping on error or unwind. Only logical bytes are exposed.

Unlike workspace scratch, these initialized mappings are not retained or charged
by the Team. The caller must budget overlap when replacing them. The cap does
not bound physical commitment: faults can trigger Linux overcommit/OOM behavior.
Node keys identify intended writers, not residency. Changing placement or
moving an owner does not migrate its pages. Memory policy, cpusets, NUMA
balancing, memory pressure and transparent huge pages affect residency.

## Linux residency diagnostic

Use a multi-node Linux machine with at least two allowed CPUs and memory nodes
on different NUMA nodes. Record `lscpu -e=CPU,NODE`, `numactl --show`,
`/proc/self/status` CPU/memory allowed lists (from the test process), `getconf
PAGESIZE`, and `/sys/kernel/mm/transparent_hugepage/enabled`. On a persistent
Team pinned to those CPUs, request nonempty per-node shares and trace
`sched_getcpu()` in the setup callback just before each writer's stores.
For each returned mapping, sample addresses at base-page offsets and invoke
`move_pages(0, count, pages, NULL, status, 0)` in the same process. Record
per-page status and query errors, then repeat after subsequent sections reuse
the buffers. Compare with fresh private anonymous mappings of identical sizes
whose page starts were written only by the pinned leader. Do not request
migration. A one-node host or denied query is missing evidence, not a passing
residency measurement.
