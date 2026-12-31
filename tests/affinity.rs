use threadteam::{affinity_mask, parse_cpu_list, AffinityError, CoreId};

#[test]
fn parse_cpu_list_reads_ranges_and_holes() {
    let ids = |list: &str| -> Vec<usize> {
        parse_cpu_list(list)
            .unwrap()
            .into_iter()
            .map(CoreId::get)
            .collect()
    };
    assert_eq!(ids("0-3,8,10-11\n"), [0, 1, 2, 3, 8, 10, 11]);
    assert_eq!(ids("0,2,4-5"), [0, 2, 4, 5]);
    assert_eq!(ids("8,0-2,2"), [0, 1, 2, 8]);
}

#[test]
fn malformed_cpu_list_is_refused() {
    for bad in [
        "", "  ", "x", "0-3,x", "3-1", "0,,1", "0,", "0-", "-1", "1-2-3", "1024", "0-1024",
    ] {
        assert_eq!(
            parse_cpu_list(bad),
            Err(AffinityError::Malformed),
            "{bad:?}"
        );
    }
}

#[test]
fn error_variants_are_described() {
    assert!(AffinityError::Malformed.to_string().contains("malformed"));
    assert!(AffinityError::Unreadable.to_string().contains("read"));
    assert!(AffinityError::Unsupported.to_string().contains("support"));
}

#[cfg(not(target_os = "linux"))]
#[test]
fn affinity_mask_is_unsupported_off_linux() {
    assert_eq!(affinity_mask(), Err(AffinityError::Unsupported));
}

#[cfg(target_os = "linux")]
fn raw_affinity() -> libc::cpu_set_t {
    // SAFETY: zeroed `cpu_set_t` is valid output for `sched_getaffinity`.
    let mut set = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
    // SAFETY: `set` is a valid `cpu_set_t`, pid 0 is the calling thread.
    let rc =
        unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    assert_eq!(rc, 0, "sched_getaffinity failed");
    set
}

#[cfg(target_os = "linux")]
fn raw_cpus(set: &libc::cpu_set_t) -> Vec<CoreId> {
    (0..libc::CPU_SETSIZE as usize)
        .filter(|&cpu| {
            // SAFETY: `cpu` is below `CPU_SETSIZE` and `set` is a valid mask.
            unsafe { libc::CPU_ISSET(cpu, set) }
        })
        .map(CoreId::new)
        .collect()
}

#[cfg(target_os = "linux")]
struct Restore(libc::cpu_set_t);

#[cfg(target_os = "linux")]
impl Drop for Restore {
    fn drop(&mut self) {
        // SAFETY: restores a valid `cpu_set_t` read from `sched_getaffinity`.
        unsafe {
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &self.0);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn affinity_mask_reports_the_calling_threads_mask() {
    let expected = raw_cpus(&raw_affinity());
    assert!(!expected.is_empty());
    let mask = affinity_mask().expect("Linux sched_getaffinity");
    assert_eq!(mask, expected);
    assert!(mask.windows(2).all(|window| window[0] < window[1]));
}

#[cfg(target_os = "linux")]
#[test]
fn affinity_mask_reports_a_mask_with_holes() {
    let before = affinity_mask().expect("Linux sched_getaffinity");
    if before.len() < 3 {
        return; // fewer than three allowed CPUs: no interior CPU to omit
    }
    let chosen = [before[0], before[2]];
    let saved = raw_affinity();
    let mut set = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
    // SAFETY: `set` is a valid `cpu_set_t`; both CPUs are below `CPU_SETSIZE`.
    unsafe {
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(chosen[0].get(), &mut set);
        libc::CPU_SET(chosen[1].get(), &mut set);
    }
    let _restore = Restore(saved);
    // SAFETY: `set` is a valid `cpu_set_t` for pid 0 (the calling thread).
    let rc = unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) };
    assert_eq!(rc, 0, "sched_setaffinity to {chosen:?} failed");
    assert_eq!(affinity_mask().unwrap(), chosen);
}
