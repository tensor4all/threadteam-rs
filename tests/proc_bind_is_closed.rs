//! `ProcBind` is a closed enum, and this file is what makes that true.
//!
//! An integration test compiles as its own crate, so the `match` below is an
//! *external* one. If `#[non_exhaustive]` is ever put on the enum, this file
//! stops compiling with `E0004` ("non-exhaustive patterns: `_` not covered")
//! instead of the regression passing silently: a unit test inside the crate
//! cannot detect it, because Rust lets the defining crate match exhaustively
//! regardless of the attribute.
//!
//! Cost of the rule: adding a variant is a minor bump. That is the trade the
//! crate chose for its predecessor, `PinStrategy` (`CHANGELOG.md`, "The enum
//! is closed"), and `ProcBind` keeps it.

use threadteam::ProcBind;

/// No `_ =>` arm, on purpose. Do not add one.
fn rank(bind: ProcBind) -> u8 {
    match bind {
        ProcBind::Primary => 0,
        ProcBind::Close => 1,
        ProcBind::Spread => 2,
        ProcBind::Auto => 3,
        ProcBind::Unpinned => 4,
    }
}

#[test]
fn every_proc_bind_is_matched_without_a_wildcard() {
    assert_eq!(rank(ProcBind::Primary), 0);
    assert_eq!(rank(ProcBind::Close), 1);
    assert_eq!(rank(ProcBind::Spread), 2);
    assert_eq!(rank(ProcBind::Auto), 3);
    assert_eq!(rank(ProcBind::Unpinned), 4);
}
