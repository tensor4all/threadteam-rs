//! Calibration of a running pool's team row (threadteam-rs#92): the shipped
//! team probe of `benches/dispatch_cost.rs` (`team/load10us-minus-10us`), run
//! inside the library under a wall-time budget, and the dispatch profile of a
//! flat section and of a tree split at chosen widths, which installs nothing.

use super::{Exec, TeamAuth};
use crate::cost::WidthCosts;
use crate::error::CalibrationError;
use crate::policy::WaitOverride;
use crate::pool::Pool;
use core::num::NonZeroUsize;
use core::sync::atomic::AtomicUsize;
use core::time::Duration;
use std::time::Instant;

/// Work in every share of a measured section; the dispatch cost is the section
/// time minus this. An empty share can finish on the caller before a member
/// wakes, so a loaded share is what the shipped rows measure.
const LOAD_NS: u64 = 10_000;
/// Timed batches per width and shape; a calibration takes their median, a
/// profile their minimum.
const BATCHES: u32 = 9;
/// The fewest sections in one batch, whatever the budget.
const MIN_ITERS: u32 = 100;
/// A measurement above this multiple of the default row is rejected
/// ([`CalibrationError::Rejected`]).
const K: u32 = 10;
/// The ladder below the token's budget, which is added as the last width (the
/// widths of the shipped probe).
const LADDER: [usize; 3] = [2, 4, 6];

/// The section a measurement times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// `limit(w).for_ranges(w, 1, ..)` on the token: one flat section of `w`
    /// loaded shares.
    Flat,
    /// [`tree_section`] over the whole token with `w` loaded leaves.
    Tree,
}

/// Where the time of a calibration comes from: the wall clock, or a scripted
/// one in the tests.
pub(crate) trait Sampler {
    /// Time since the calibration started.
    fn elapsed(&self) -> Duration;
    /// Runs `iters` back-to-back sections of `shape` with `width` loaded
    /// shares (or leaves) on the team token `token`, each spinning for
    /// [`LOAD_NS`], and returns their total time.
    fn batch(
        &mut self,
        token: &mut Exec<'_>,
        shape: Shape,
        width: NonZeroUsize,
        iters: u32,
    ) -> Duration;
}

/// The wall clock and real sections.
struct Wall(Instant);

impl Sampler for Wall {
    fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }

    fn batch(
        &mut self,
        token: &mut Exec<'_>,
        shape: Shape,
        width: NonZeroUsize,
        iters: u32,
    ) -> Duration {
        let start = Instant::now();
        match shape {
            Shape::Flat => {
                for _ in 0..iters {
                    token.reborrow().limit(width).for_ranges(
                        width.get(),
                        NonZeroUsize::MIN,
                        |_| spin_for(LOAD_NS),
                    );
                }
            }
            Shape::Tree => {
                for _ in 0..iters {
                    tree_section(token.reborrow(), width.get(), &|| spin_for(LOAD_NS));
                }
            }
        }
        start.elapsed()
    }
}

/// The two halves of a tree node of `slots` slots and `leaves >= 2` leaves, as
/// `(slots, leaves)`: `leaves / 2` leaves on the left, and the slots split in
/// proportion with the remainder going to the first leaves, so every leaf of
/// the whole tree gets `slots / leaves` or one more slot.
fn tree_shares(slots: usize, leaves: usize) -> [(usize, usize); 2] {
    let left = leaves / 2;
    let left_slots = (slots / leaves) * left + (slots % leaves).min(left);
    [(left_slots, left), (slots - left_slots, leaves - left)]
}

/// One tree section: a balanced binary tree of two-way
/// [`fork_sized`](Exec::fork_sized) over the whole of `token` with `leaves`
/// leaves (at most the token's budget), each of which runs `leaf` once.
fn tree_section(token: Exec<'_>, leaves: usize, leaf: &(impl Fn() + Sync)) {
    if leaves <= 1 {
        leaf();
        return;
    }
    let halves = tree_shares(token.budget().get(), leaves);
    token
        .fork_sized(&[halves[0].0, halves[1].0], |i, child| {
            tree_section(child, halves[i].1, leaf)
        })
        // Both shares are at least their leaf count (the budget is at least
        // `leaves`), hence nonzero, and they sum to the budget.
        .expect("tree shares are nonzero and sum to the token's budget");
}

fn spin_for(ns: u64) {
    let start = Instant::now();
    while start.elapsed().as_nanos() < u128::from(ns) {
        core::hint::spin_loop();
    }
}

/// The ladder of a token of `top` slots: 2, 4 and 6 up to `top`, then `top`
/// (capped at the widest anchor a row holds). Strictly increasing from 2.
fn ladder(top: NonZeroUsize) -> ([NonZeroUsize; LADDER.len() + 1], usize) {
    let top = top.get().min(usize::from(u16::MAX));
    let mut widths = [NonZeroUsize::MIN; LADDER.len() + 1];
    let mut len = 0;
    for w in LADDER.into_iter().filter(|&w| w < top).chain([top]) {
        if let Some(w) = NonZeroUsize::new(w) {
            widths[len] = w;
            len += 1;
        }
    }
    (widths, len)
}

/// The time one measured section is expected to take on the default row.
fn per_call(default: &WidthCosts, width: NonZeroUsize) -> Duration {
    Duration::from_nanos(LOAD_NS).saturating_add(default.at(width))
}

/// Sections per timed batch of a measurement at `width` that gets the wall
/// time `slot` per batch on the `default` row; at least [`MIN_ITERS`].
fn iters(slot: Duration, default: &WidthCosts, width: NonZeroUsize) -> u32 {
    let iters = slot.as_nanos() / per_call(default, width).as_nanos().max(1);
    u32::try_from(iters).unwrap_or(u32::MAX).max(MIN_ITERS)
}

/// The smallest budget that measures one shape at every width of `widths`:
/// 10 slots of [`MIN_ITERS`] sections at the `default` row's cost per width,
/// the 9 timed batches and the warm-up.
fn needed(default: &WidthCosts, widths: &[NonZeroUsize]) -> Duration {
    widths.iter().fold(Duration::ZERO, |sum, &w| {
        sum.saturating_add(per_call(default, w).saturating_mul((BATCHES + 1) * MIN_ITERS))
    })
}

/// Measures every width of `widths` on the team token `token` and checks it
/// against `default`: the anchors of the row, in ladder order.
fn ladder_anchors(
    sampler: &mut impl Sampler,
    token: &mut Exec<'_>,
    widths: &[NonZeroUsize],
    default: &WidthCosts,
    budget: Duration,
) -> Result<[(usize, Duration); LADDER.len() + 1], CalibrationError> {
    // One batch is at most budget / (widths * (batches + 1)).
    let slot = budget / (widths.len() as u32 * (BATCHES + 1));
    let mut anchors = [(0usize, Duration::ZERO); LADDER.len() + 1];
    for (anchor, &w) in anchors.iter_mut().zip(widths) {
        let iters = iters(slot, default, w);
        let measured = measure(&mut *sampler, &mut *token, Shape::Flat, w, iters, budget)?.median;
        let limit = default.at(w).saturating_mul(K);
        if measured.is_zero() || measured > limit {
            return Err(CalibrationError::Rejected {
                width: w,
                measured,
                limit,
            });
        }
        *anchor = (w.get(), measured);
    }
    Ok(anchors)
}

/// The minimum and the median over [`BATCHES`] of the mean cost per section
/// of `shape` minus the load, after a warm-up of `iters / 10 + 10` sections (as
/// `per_call_ns` in the bench). The deadline is checked before every batch,
/// warm-up included, so the call overruns `budget` by at most one batch. Zero
/// for a value at or below zero.
fn measure(
    sampler: &mut impl Sampler,
    token: &mut Exec<'_>,
    shape: Shape,
    width: NonZeroUsize,
    iters: u32,
    budget: Duration,
) -> Result<DispatchSample, CalibrationError> {
    let exhausted = CalibrationError::BudgetExhausted { width };
    if sampler.elapsed() >= budget {
        return Err(exhausted);
    }
    sampler.batch(token, shape, width, iters / 10 + 10);
    let mut ns = [0f64; BATCHES as usize];
    for slot in &mut ns {
        if sampler.elapsed() >= budget {
            return Err(exhausted);
        }
        let t = sampler.batch(token, shape, width, iters);
        *slot = t.as_nanos() as f64 / f64::from(iters) - LOAD_NS as f64;
    }
    ns.sort_by(f64::total_cmp);
    let at_least_zero = |ns: f64| {
        let ns = ns.round();
        if ns > 0.0 {
            Duration::from_nanos(ns as u64)
        } else {
            Duration::ZERO
        }
    };
    Ok(DispatchSample {
        min: at_least_zero(ns[0]),
        median: at_least_zero(ns[ns.len() / 2]),
    })
}

/// One width of a [`DispatchProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchPoint {
    /// The measured width: shares of the flat section, leaves of the tree.
    pub width: NonZeroUsize,
    /// `limit(width).for_ranges(width, 1, ..)` on the team token, shares
    /// loaded: the section [`Exec::calibrate_dispatch_costs`] measures.
    pub flat: DispatchSample,
    /// A balanced binary tree of two-way [`fork_sized`](Exec::fork_sized)
    /// with `width` leaves over the whole token, leaves loaded.
    pub tree: DispatchSample,
}

/// The estimate and the diagnostic of one measured shape at one width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchSample {
    /// The estimate: the minimum over the timed batches of the mean cost per
    /// section, minus the load. Interference only adds time, so the fastest
    /// batch is the closest to the cost itself.
    pub min: Duration,
    /// For diagnosis: the median of the same batches. A median far above
    /// `min` marks a disturbed measurement.
    pub median: Duration,
}

/// What [`Exec::profile_dispatch_costs`] measured, one point per requested
/// width, in request order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchProfile {
    points: Vec<DispatchPoint>,
}

impl DispatchProfile {
    /// The measured points, one per requested width, in request order.
    pub fn points(&self) -> &[DispatchPoint] {
        &self.points
    }
}

impl Exec<'_> {
    /// Measures this pool's team row at the ladder widths up to
    /// [`budget`](Self::budget) within the wall time `budget` and installs it
    /// for every team-priced read of the pool.
    ///
    /// For a library that holds only a token: the class row of
    /// [`DispatchCosts::host_default`](crate::DispatchCosts::host_default) can
    /// be off by several times on a given host, and this replaces it with the
    /// host's own measurement instead of a second cost model.
    ///
    /// # Method
    ///
    /// The shipped team probe (`benches/dispatch_cost.rs`,
    /// `team/load10us-minus-10us`): back-to-back
    /// `reborrow().limit(w).for_ranges(w, 1, ..)` calls on a team token, whose
    /// `w` shares each spin for 10 us, minus those 10 us, at the widths 2, 4
    /// and 6 up to the token's budget plus the budget itself. Per width a
    /// warm-up, then the median of 9 batches of the mean nanoseconds per call.
    /// Each call is the full [`for_ranges`](Self::for_ranges) entry a consumer
    /// pays: the leader's home check, the section and its join, and the
    /// ledger bookkeeping when that feature is on.
    ///
    /// A token that carries a team measures on itself. A plain token reserves
    /// its members for the call as [`team`](Self::team) does (the root scope
    /// places them when pinning is on) and measures on a team token over that
    /// reservation, which records the scope's placement the way a
    /// [`Team`](crate::Team)'s whole-team scope does, so each call takes the
    /// path of a placed team token. Above the largest measured width the row
    /// extrapolates as
    /// [`WidthCosts`] documents; calibrate from a token whose budget is the
    /// pool's width to cover the whole pool.
    ///
    /// # Budget
    ///
    /// `budget` bounds the whole call. The minimum reserves, at every width, 10
    /// slots of 100 sections at the default row's cost: the 9 timed batches of
    /// at least 100 sections and the warm-up (which runs `iters / 10 + 10`
    /// sections, 20 at the minimum). A budget below it is refused before any
    /// section runs. Otherwise every width gets an
    /// equal share; the deadline is checked before every batch, so the call
    /// overruns by at most one batch.
    ///
    /// # What is installed
    ///
    /// All or nothing: on `Ok` the returned row replaces the team row of
    /// [`Pool::dispatch_costs`](crate::Pool::dispatch_costs) and every
    /// team-priced read of the pool: [`dispatch_cost`](Self::dispatch_cost),
    /// [`pays`](Self::pays) and `width_for*` of team tokens (tokens with team
    /// authority, including those that existed before the call) and of every
    /// [`TeamExec`](crate::TeamExec); on `Err` nothing is installed. A plain
    /// token's own reads price from the in-pool and outside rows, which are not
    /// calibrated and do not move. A decision already in flight finishes on the
    /// row it read; a decision never mixes the two rows.
    ///
    /// A measurement is accepted when `0 < measured <= 10 * default` at every
    /// width, where `default` is the pool's default team row
    /// ([`DispatchCosts::for_class`](crate::DispatchCosts::for_class)); the
    /// multiple is fixed.
    ///
    /// # Errors
    ///
    /// [`CalibrationError`], and the table is unchanged with each of them:
    /// [`Serial`](CalibrationError::Serial) for [`Exec::serial`] and every
    /// token of one slot, [`ExplicitCosts`](CalibrationError::ExplicitCosts)
    /// for a pool built with
    /// [`PoolBuilder::dispatch_costs`](crate::PoolBuilder::dispatch_costs)
    /// (neither runs a section); [`AlreadyCalibrated`](CalibrationError::AlreadyCalibrated)
    /// after an earlier success; [`BudgetTooSmall`](CalibrationError::BudgetTooSmall),
    /// [`BudgetExhausted`](CalibrationError::BudgetExhausted),
    /// [`TeamUnavailable`](CalibrationError::TeamUnavailable) and
    /// [`Rejected`](CalibrationError::Rejected).
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use std::time::Duration;
    /// use threadteam::{DispatchCosts, DispatchKind, Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(2).acquire_timeout(Duration::from_secs(10)).build()?;
    /// let mut exec = Exec::new(&pool, 2)?;
    /// let two = NonZeroUsize::new(2).unwrap();
    /// match exec.calibrate_dispatch_costs(Duration::from_millis(500)) {
    ///     Ok(row) => assert_eq!(pool.dispatch_costs().cost(DispatchKind::Team, two), row.at(two)),
    ///     // Rejected, out of budget, or a pool of width 1 without `parallel`.
    ///     Err(_) => assert_eq!(pool.dispatch_costs(), DispatchCosts::host_default()),
    /// }
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn calibrate_dispatch_costs(
        &mut self,
        budget: Duration,
    ) -> Result<WidthCosts, CalibrationError> {
        self.calibrate_by(budget, &mut Wall(Instant::now()))
    }

    /// [`calibrate_dispatch_costs`](Self::calibrate_dispatch_costs) on the time
    /// of `sampler`.
    pub(crate) fn calibrate_by(
        &mut self,
        budget: Duration,
        sampler: &mut impl Sampler,
    ) -> Result<WidthCosts, CalibrationError> {
        let pool = match self.pool {
            Some(pool) if self.budget.get() >= 2 => pool,
            _ => return Err(CalibrationError::Serial),
        };
        let awake = &*pool.awake;
        let default = *awake.calibration_base()?;
        let (widths, len) = ladder(self.budget);
        let widths = &widths[..len];
        let needed = needed(&default, widths);
        if budget < needed {
            return Err(CalibrationError::BudgetTooSmall { needed });
        }
        let anchors = self.on_team_token(pool, |token| {
            ladder_anchors(sampler, token, widths, &default, budget)
        })?;
        // The ladder is 2, 4, 6 below the budget and then the budget, capped at
        // u16::MAX, with the budget at least 2: at most four strictly increasing
        // widths in 2..=u16::MAX, which `from_anchors` always accepts.
        let row = WidthCosts::from_anchors(&anchors[..len])
            .expect("a ladder of at most four strictly increasing widths from 2 to u16::MAX");
        awake.install_team_row(row)?;
        Ok(row)
    }

    /// Measures the dispatch cost of a flat section and of a balanced tree
    /// split at each of `widths`, within the wall time `budget`. Measures
    /// only: installs nothing, and no pool table or default row changes.
    ///
    /// For a caller that chooses among many widths or divides a token by
    /// nested [`fork_sized`](Self::fork_sized) calls: the row
    /// [`calibrate_dispatch_costs`](Self::calibrate_dispatch_costs) installs
    /// holds four anchors of the flat section and interpolates between them,
    /// and it does not predict a tree split.
    ///
    /// # Method
    ///
    /// Per width `w`, two shapes, each loaded with 10 us of spinning that is
    /// subtracted again:
    ///
    /// * **flat**: `reborrow().limit(w).for_ranges(w, 1, ..)` on a team token,
    ///   whose `w` shares each spin: the section the calibration measures;
    /// * **tree**: a balanced binary tree over the **whole** token (its full
    ///   [`budget`](Self::budget) `B`) with `w` leaves. A node with `t > 1`
    ///   leaves puts `t / 2` of them on the left and the rest on the right,
    ///   and of its `s` slots `(s / t) * (t / 2) + min(s % t, t / 2)` on the
    ///   left and the rest on the right, through
    ///   `fork_sized(&[left_slots, right_slots], ..)`; a leaf spins once.
    ///   The leaves run in parallel, so the load is on the critical path once.
    ///
    /// Each (shape, width) gets a warm-up, then 9 timed batches of the mean
    /// nanoseconds per section; [`DispatchSample::min`] is the smallest batch
    /// (the estimate: interference only adds time) and
    /// [`DispatchSample::median`] the middle one (for diagnosis). The token
    /// path is that of the calibration: a token that carries a team measures
    /// on itself, a plain token reserves its members for the call and
    /// measures on a placed team token over that reservation.
    ///
    /// A measured value is returned as it is: a zero (the load hid the cost)
    /// or a value far above the default row (a wake after the members parked,
    /// a disturbed run) is not refused, unlike the calibration's acceptance
    /// band. Read `median` next to `min` to judge it.
    ///
    /// # Budget
    ///
    /// `budget` bounds the whole call. The minimum reserves, for both shapes at
    /// every requested width, 10 slots of 100 sections at the default row's
    /// cost, as the calibration does for its ladder; a budget below it is
    /// refused before any section runs. Otherwise every (shape, width) gets an
    /// equal share; the deadline is checked before every batch, so the call
    /// overruns by at most one batch.
    ///
    /// # What is installed
    ///
    /// Nothing. [`Pool::dispatch_costs`](crate::Pool::dispatch_costs) and every
    /// cost read return what they returned before the call. The profile runs
    /// after a calibration and on a pool built with
    /// [`PoolBuilder::dispatch_costs`](crate::PoolBuilder::dispatch_costs).
    ///
    /// # Errors
    ///
    /// [`CalibrationError`]: [`Serial`](CalibrationError::Serial) for
    /// [`Exec::serial`] and every token of one slot, whatever `widths` is;
    /// [`InvalidWidth`](CalibrationError::InvalidWidth) for the first width
    /// outside `2..=budget()` or not above the one before it (the list must be
    /// strictly increasing); [`BudgetTooSmall`](CalibrationError::BudgetTooSmall)
    /// (none of these runs a section);
    /// [`BudgetExhausted`](CalibrationError::BudgetExhausted) and
    /// [`TeamUnavailable`](CalibrationError::TeamUnavailable). An empty
    /// `widths` on a token of two or more slots returns an empty profile
    /// without running anything.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use std::time::Duration;
    /// use threadteam::{CalibrationError, DispatchCosts, Exec, Pool};
    ///
    /// let pool = Pool::builder().threads(4).acquire_timeout(Duration::from_secs(10)).build()?;
    /// let mut exec = Exec::new(&pool, 4)?;
    /// let widths = [2, 4].map(|w| NonZeroUsize::new(w).unwrap());
    /// match exec.profile_dispatch_costs(&widths, Duration::from_millis(500)) {
    ///     Ok(profile) => {
    ///         let measured: Vec<_> = profile.points().iter().map(|p| p.width).collect();
    ///         assert_eq!(measured, widths);
    ///         assert!(profile.points().iter().all(|p| p.tree.min <= p.tree.median));
    ///     }
    ///     // A pool of width 1 without `parallel`.
    ///     Err(CalibrationError::Serial) => assert_eq!(exec.budget().get(), 1),
    ///     // Out of budget, or members that could not be reserved.
    ///     Err(_) => {}
    /// }
    /// // Nothing was installed.
    /// assert_eq!(pool.dispatch_costs(), DispatchCosts::host_default());
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    pub fn profile_dispatch_costs(
        &mut self,
        widths: &[NonZeroUsize],
        budget: Duration,
    ) -> Result<DispatchProfile, CalibrationError> {
        self.profile_by(widths, budget, &mut Wall(Instant::now()))
    }

    /// [`profile_dispatch_costs`](Self::profile_dispatch_costs) on the time of
    /// `sampler`.
    pub(crate) fn profile_by(
        &mut self,
        widths: &[NonZeroUsize],
        budget: Duration,
        sampler: &mut impl Sampler,
    ) -> Result<DispatchProfile, CalibrationError> {
        let pool = match self.pool {
            Some(pool) if self.budget.get() >= 2 => pool,
            _ => return Err(CalibrationError::Serial),
        };
        let mut below = 1;
        for &width in widths {
            if width.get() <= below || width > self.budget {
                return Err(CalibrationError::InvalidWidth { width });
            }
            below = width.get();
        }
        if widths.is_empty() {
            return Ok(DispatchProfile { points: Vec::new() });
        }
        let default = *pool.awake.built_team_row();
        let needed = needed(&default, widths).saturating_mul(2);
        if budget < needed {
            return Err(CalibrationError::BudgetTooSmall { needed });
        }
        // One batch is at most budget / (2 shapes * widths * (batches + 1)).
        let slots = u32::try_from(widths.len())
            .unwrap_or(u32::MAX)
            .saturating_mul(2 * (BATCHES + 1));
        let slot = budget / slots;
        let points = self.on_team_token(pool, |token| {
            widths
                .iter()
                .map(|&width| {
                    let iters = iters(slot, &default, width);
                    let mut sample =
                        |shape| measure(&mut *sampler, &mut *token, shape, width, iters, budget);
                    Ok(DispatchPoint {
                        width,
                        flat: sample(Shape::Flat)?,
                        tree: sample(Shape::Tree)?,
                    })
                })
                .collect()
        })?;
        Ok(DispatchProfile { points })
    }

    /// Runs `f` on a team token over this token's whole budget: this token if
    /// it carries a team, else a team token over members reserved for the call.
    fn on_team_token<R>(
        &mut self,
        pool: &Pool,
        f: impl FnOnce(&mut Exec<'_>) -> Result<R, CalibrationError>,
    ) -> Result<R, CalibrationError> {
        if self.team.is_some() {
            // A token with team authority measures on itself: the sections are
            // the ones its own consumers dispatch.
            return f(self);
        }
        // A plain token reserves members for the call, and the sections run
        // on a team token over that reservation. The scope records its home
        // as a `Team`'s root scope over the whole budget does, so the token's
        // sections take the path of a placed team token.
        let home = AtomicUsize::new(0);
        let top = self.budget;
        self.team_scope(WaitOverride::new(), Some(&home), |team| {
            let awake = match team.awake {
                Some(awake) if team.size() == top => awake,
                _ => return Err(CalibrationError::TeamUnavailable),
            };
            let mut token = Exec {
                pool: Some(pool),
                budget: top,
                child: false,
                track: team.track.alias(),
                team: Some(TeamAuth {
                    awake,
                    ids: team.ids,
                    policy: team.policy,
                    over: team.over,
                    reserved: team.ids.len(),
                    placement: Some(&home),
                    lead_node: crate::pin::NO_NODE,
                    owner: crate::pin::NO_OWNER,
                }),
                _leader: None,
            };
            f(&mut token)
        })
        .map_err(|_| CalibrationError::TeamUnavailable)?
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests;
