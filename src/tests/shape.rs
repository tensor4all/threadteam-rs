//! The section shape follows the row in force: a calibrated row rebuilds the
//! fan-out table and the first two-level width, and a calibration measures with
//! every section flat.

use crate::cost::{DispatchCosts, HostClass};

#[test]
fn an_installed_row_rebuilds_the_shape_and_calibration_measures_flat() {
    let pool = crate::Pool::builder()
        .threads(20)
        .dispatch_costs(DispatchCosts::for_class(HostClass::Aarch64Apple))
        .build()
        .unwrap();
    let aw = &*pool.awake;
    // Apple row: q = 12 is flat, the first two-level width is 17 (16 targets) in a pool of 20;
    // without `parallel` the pool has width 1 and no width is two-level.
    let wide = aw.len_slots() >= 17;
    let apple_from = if wide { 16 } else { usize::MAX };
    assert_eq!(aw.shape_state(12), (apple_from, 0));
    {
        let _flat = aw.flat_while_calibrating();
        assert_eq!(aw.shape_state(12).0, usize::MAX);
    }
    assert_eq!(aw.shape_state(12).0, apple_from);
    // The x86_64-avx512 row: two-level from 12 participants (11 targets), f = 3.
    let row = *DispatchCosts::for_class(HostClass::X86_64Avx512).team_row();
    aw.install_team_row(row).unwrap();
    let avx512_from = if wide { 11 } else { usize::MAX };
    assert_eq!(aw.shape_state(12), (avx512_from, if wide { 3 } else { 0 }));
    // With no group head parked, the row's fan-out is taken (the parked-head
    // rule itself is exercised end-to-end by tests/section_shape.rs).
    assert_eq!(aw.fanout(11, |pos| pos), if wide { 3 } else { 0 });
    // The guard restores the installed row's width, not the built one's.
    drop(aw.flat_while_calibrating());
    assert_eq!(aw.shape_state(12).0, avx512_from);
}
