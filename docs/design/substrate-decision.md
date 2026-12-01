# Substrate decision: keep Rayon until a measurement separates it

Decision record for threadteam-rs#97. Written 2026-12-01 against `main` at `218dfad` (0.6.1 plus Unreleased).

## 1. Decision

**Keep the Rayon substrate on `main`: outcome 4 of #97 ("if none holds, record that and keep the Rayon substrate").**
No stage B (internal substrate boundary, own-thread worker loop ported behind it) is started, because no measurement
attributes a cost to the substrate. #20 (`main` on Rayon, own threads on `develop`) is not reopened; this note only
records that nothing since then justifies reopening it.

## 2. Evidence, and what each item can and cannot show

Every number below was measured by someone else and is quoted from the linked source. This note took no measurement.

| source | what it says (attributed) | can show | cannot show |
|---|---|---|---|
| [colmat-rs#330](https://github.com/tensor4all/colmat-rs/issues/330), comment of 2026-11-30 (EPYC 7702, job 3233514) and the 2026-11-30 follow-up (job 3234165) | A 64-column, 8192-row panel takes 1.9 ms alone. About 128 panels come to ~120 ms against a ~1.4 s LU at n = 8192, about 9 % (the author's upper bound). A free panel would gain at most ~9 %; the best measured group speed-up (2.3x at 64T) at most ~5 %. The model engages a panel group only on steps that carry <10 % of the update work at 64T. Step-1 candidate over main at 16T: 0.97–0.99 in every round. | That **at this shape (n = 8192, 16–64T, this host) the panel cannot be the limiter, on any substrate**: the bound does not depend on how tasks are scheduled. | Anything about the substrate. It is a consumer measurement of depth-1 look-ahead. It does not separate "Rayon's substrate" from "the panel's own work", because no arm runs the same work on another substrate and nothing times a ready panel waiting behind far-update tiles. The depth-2 step that the issue expected to stress the substrate (#330 step 2) has not been run, and the author recommends not starting it at this shape. |
| same, the end-to-end figures 1425 / 1404 / 1395 ms at 16 / 32 / 64T | Round 1 of job 3233514. | Nothing on its own: the source marks them as not quotable. | **That LU "does not scale 16 → 64T".** The repeat (job 3234165, other node) has main at 1571–1648 / 1216–1250 ms at 16 / 32T, and at 64T the median sits at ~2.35 s while the minimum wanders 1.2–1.8 s (bimodal). This note does not use the three round-1 numbers; it uses the share-of-runtime bound above, which does not depend on them. |
| [threadteam-rs#96](https://github.com/tensor4all/threadteam-rs/pull/96) (closed, withdrawn by its author) | Measure-only dispatch profile, flat and tree-split sections: tree 1.2–1.7x the flat row on a 12-core Apple host. Withdrawn because the downstream tree split was a leftover, not a requirement. | A cost of the **team dispatch shape**. | Anything about the substrate; the premise was withdrawn. The follow-up, #98 (flat vs tree on a 2 x Xeon 9242 at 96 slots; its reading points at the leader's publish and the shared completion counter, which are team code, not Rayon), was handled inside threadteam by #99. |
| #97's own answer on API sufficiency (colmat#330 step-1 comments) | `TeamExec::run_with` + `Participant::barrier` on a `with_width` child was enough for the parallel panel. | That the motivating consumer's **step 1** lacked no entry on `main`. | Step 2. #97 expected the substrate to matter at depth 2 (priority, helping while waiting, resizing the split), and that step has not been run. "Sufficed" is a statement about depth 1 only. |
| `threadteam` 0.6.1 (`CHANGELOG.md`: #77 leader pin held for the token's life; #67 mint writes the spin budget only on change) | Two defects in threadteam's own code, with their own before/after numbers. | That cost seen in some consumer runs was threadteam's own. | Anything for or against Rayon: both are in the team layer and would exist on either substrate. |
| [#79](https://github.com/tensor4all/threadteam-rs/issues/79) | Design study (Apple M2, no pinning, diagnostic probe): plain Rayon code inside `external` runs at pool width, not budget; a cached separate Rayon pool costs ~5–22 µs per call. Presupposes the own-thread line on `develop`. Its Linux hand-over latency and Rayon idle-tail items are unchecked. | A real contract gap for **Rayon-native callbacks** (budget by convention only). | A kernel that needs another substrate. It is an input, as #97 says, not a named kernel with a measured loss, and its open items are unmeasured. |

What the table adds up to: nothing here measures a cost that is attributable to the Rayon substrate. The one kernel
that was named has, so far, only shown that its panel is too small a share to decide anything at the shape measured.
That is not evidence that Rayon is enough for depth 2; it is the absence of a measurement that would say it is not.
**That is why the decision is "keep Rayon until a measurement does", and not "Rayon is sufficient".**

## 3. The falsifier

One measurement flips the decision. It is #330 step 2 taken at a shape where it can see the substrate:

1. **Pick a shape where the panel is not negligible.** Use `panel_speedup_probe` (colmat) to find an (n, T, host) cell
   where panels are at least 25 % of main's end-to-end time (a free panel then bounds the gain at ≥ 25 %, far above
   the ~9 % of n = 8192), and where main is not bimodal across rounds. The 16T cells on the EPYC host were stable.
   colmat's worklog of 2026-11-19 reports the narrow levels at 546 of 1153 µs at 8T, n = 512 (quoted in #330), so
   small n at 8–16T is the place to look.
2. **Build depth-2 look-ahead on `main` as it is** (hand-built per-tile counters, as #330 step 2 describes) and
   timestamp, per step, from the moment panel k + 2 is ready to the moment it starts.
3. **The decision flips to "start stage B" if** that ready-to-start wait, summed over the factorization, is at least
   10 % of end-to-end time (the threshold is this note's proposal; the maintainers may move it), the sign holds in two
   rounds with median and minimum agreeing, **and** the wait is shown to come from one of the three conflicts named in
   #97 (no priority behind far-update tiles; Rayon's unrestricted helping while a member waits; a split that cannot be
   resized while a step runs) and not from a missing entry on `main`. A missing entry is a bug fixed on `main`, as #97
   step 2 says.
4. **The decision stays if** the wait is under that threshold at a shape where the ceiling is ≥ 25 %, or if depth 2 does
   not pay even with the conflicts worked around (#330 says that is also an answer).

The owner is the colmat-rs#330 step-2 worklog, which #97's item 2 already asks for. This note does not ask for it to
be started at n = 8192, where its own author found a ceiling of ~9 %.

## 4. Rejected, and why

- **Rebasing `develop`.** `main` is 85 commits ahead of `develop` and `develop` has 1 commit `main` lacks (merge base
  `302c37d`, the 0.2.0 own-thread release). `src/` differs by about 6500 deleted lines against `main`, and every one of
  the 85 commits (placement, dispatch costs, calibration, fixes) would have to be replayed onto the own-thread loop.
  That is stage B's cost without stage B's reason, paid before any measurement asks for it. If the falsifier flips,
  stage B ports the worker loop behind a boundary on `main`, as #97 already says.
- **A compile-time choice (a cargo feature selecting the substrate).** It keeps both substrates alive in CI, in the
  loom models and in the pre-push checklist, which is the maintenance cost of stage B paid up front. Cargo features
  also unify across a dependency graph, so one binary could not have two consumers pick different substrates. It
  does not answer the question either: it ships an option instead of measuring whether the option is needed.
- **Waiting for #79.** #79 asks a different question (the width and pinning of Rayon-native callbacks inside
  `external`) and presupposes `develop`. Its open items are unmeasured. The falsifier above does not depend on it,
  and #79 can go on in its own right. If it turns out to need a substrate change, that is a second input to this
  decision, not a precondition for recording it.
- **Starting stage B now.** The only argument for it would be that #330 shows Rayon is not enough. It shows the panel
  is not the limiter at one shape. That is not a measurement of the substrate, so it cannot overturn #20.
