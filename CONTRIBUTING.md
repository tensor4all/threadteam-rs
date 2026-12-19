<!-- unified contribution policy: ../../docs/contributing/rust-repositories.md in tensor4all/tensor4all-meta -->
# Contributing to threadteam-rs

The rules that apply to every Rust repository in `tensor4all` are in one place:
**[tensor4all-meta · docs/contributing/rust-repositories.md](https://github.com/tensor4all/tensor4all-meta/blob/main/docs/contributing/rust-repositories.md)**.
Read that first — it covers the issue-first workflow, what a pull request body has to contain, red-first tests, the
gates every repository runs, the review requirement, and the version policy.

This file only records what is specific to `threadteam-rs`:

## Local facts

- **MSRV**: Rust 1.89, declared as `rust-version = "1.89"` in `Cargo.toml` (no `rust-toolchain.toml`). The `msrv`
  CI lane installs toolchain `1.89.0` and builds and tests the crate with it. CI otherwise pins `stable`, and `nightly`
  only in the `placement` lane that runs `cargo-public-api`.
- **Feature combinations CI builds**: `cargo test --profile ci` (default, which is `parallel`), `cargo test --profile ci --all-features` and
  `cargo test --profile ci --no-default-features`, each on Linux and macOS; `clippy --all-targets` with `--all-features` and with
  `--no-default-features`; and a `loom` lane running `RUSTFLAGS="--cfg loom" cargo test --release --test loom_park`.
  The `ledger`, `test-hooks` and `trace` features are test support and are enabled only by the test lanes.
- **Platforms claimed**: `ubuntu-latest` and `macos-latest`. The crate has Linux-only (`sched_getaffinity`) and
  Apple-only (`pthread_set_qos_class_self_np`) code; no other target is built.
- **Local gate**: `cargo test --profile ci --all-features` (`[profile.ci]` in `Cargo.toml`; it inherits `test`).

## Anything here that departs from the shared rules

None.

This repository adds a `loom` model of the park/wake handshake and a `deny`/`cargo-public-api` placement check (no
`rayon` type in the public API).
