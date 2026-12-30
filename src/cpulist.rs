//! The crate's one parser for Linux CPU lists (`"0-3,8,10-11"`).

use crate::affinity::AffinityError;
use crate::topology::CoreId;

/// The largest CPU id this crate supports, plus one: the bits of a Linux
/// `cpu_set_t`.
pub(crate) const MAX_CPUS: usize = 1024;

/// Parses a Linux CPU list (`"0-3,8,10-11"`) strictly.
///
/// Returns the CPUs in ascending order without duplicates. Empty input, an
/// empty piece, a reversed range, a non-numeric field, a trailing `-`, or a CPU
/// id at or above 1024 is refused with [`AffinityError::Malformed`]. Sysfs
/// topology files use the crate's lenient variant, which skips malformed
/// pieces and drops ids at or above 1024.
///
/// # Errors
///
/// [`AffinityError::Malformed`] when the text is not a valid CPU list.
///
/// # Examples
///
/// ```
/// use threadteam::{parse_cpu_list, CoreId};
///
/// let cpus = parse_cpu_list("0-2,8,10-11")?;
/// assert_eq!(cpus, vec![
///     CoreId::new(0), CoreId::new(1), CoreId::new(2),
///     CoreId::new(8), CoreId::new(10), CoreId::new(11),
/// ]);
/// assert!(parse_cpu_list("0-3,x").is_err());
/// # Ok::<(), threadteam::AffinityError>(())
/// ```
pub fn parse_cpu_list(list: &str) -> Result<Vec<CoreId>, AffinityError> {
    let trimmed = list.trim();
    if trimmed.is_empty() {
        return Err(AffinityError::Malformed);
    }
    let mut cpus = Vec::new();
    for piece in trimmed.split(',') {
        let (lo, hi) = parse_piece(piece.trim()).ok_or(AffinityError::Malformed)?;
        if hi >= MAX_CPUS {
            return Err(AffinityError::Malformed);
        }
        cpus.extend(lo..=hi);
    }
    cpus.sort_unstable();
    cpus.dedup();
    Ok(cpus.into_iter().map(CoreId::new).collect())
}

/// Parses a sysfs CPU list (`"0-3,8,10-11"`). Malformed pieces are skipped;
/// ids at or past [`MAX_CPUS`] are dropped.
pub(crate) fn parse_cpulist(list: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for piece in list.trim().split(',').filter(|p| !p.is_empty()) {
        let Some((lo, hi)) = parse_piece(piece.trim()) else {
            continue;
        };
        if lo >= MAX_CPUS {
            continue;
        }
        cpus.extend(lo..=hi.min(MAX_CPUS - 1));
    }
    cpus
}

/// Parses one piece (`"5"` or `"10-11"`) into an inclusive range.
fn parse_piece(piece: &str) -> Option<(usize, usize)> {
    if piece.is_empty() {
        return None;
    }
    let mut ends = piece.splitn(2, '-').map(|n| n.trim().parse::<usize>());
    match (ends.next(), ends.next()) {
        (Some(Ok(lo)), None) => Some((lo, lo)),
        (Some(Ok(lo)), Some(Ok(hi))) if lo <= hi => Some((lo, hi)),
        _ => None,
    }
}
