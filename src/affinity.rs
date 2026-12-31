//! The calling thread's CPU affinity mask.

use crate::topology::CoreId;

/// Why a CPU list or the calling thread's affinity mask could not be returned.
///
/// The enum is `#[non_exhaustive]`: match with a wildcard arm.
///
/// # Examples
///
/// ```
/// use threadteam::AffinityError;
///
/// assert!(AffinityError::Malformed.to_string().contains("malformed"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum AffinityError {
    /// [`parse_cpu_list`](crate::parse_cpu_list) was given empty or malformed
    /// text, or a CPU id at or above 1024. Never returned by
    /// [`affinity_mask`].
    #[error("malformed CPU list")]
    Malformed,
    /// The platform has per-thread CPU affinity (Linux), but the calling
    /// thread's mask could not be read.
    #[error("the calling thread's CPU affinity mask could not be read")]
    Unreadable,
    /// The platform has no per-thread CPU affinity mask (anything but Linux).
    #[error("the platform does not support per-thread CPU affinity masks")]
    Unsupported,
}

/// The calling thread's CPU affinity mask as OS CPU ids, ascending without
/// duplicates.
///
/// On Linux this reads the calling thread's mask with `sched_getaffinity`.
/// A thread that this crate has placed (for example a team leader inside a
/// scope) reports the mask it currently runs on, not the wider set it was
/// placed in. On any other target the platform has no per-thread affinity mask.
///
/// # Errors
///
/// * [`AffinityError::Unreadable`]: Linux has per-thread affinity, but the
///   kernel refused to read the mask (or returned an empty mask).
/// * [`AffinityError::Unsupported`]: the platform has no per-thread affinity
///   mask (not Linux).
///
/// # Examples
///
/// ```
/// use threadteam::{affinity_mask, AffinityError};
///
/// match affinity_mask() {
///     Ok(cpus) => assert!(cpus.windows(2).all(|w| w[0] < w[1])),
///     Err(AffinityError::Unsupported) => {} // not Linux
///     Err(AffinityError::Unreadable) => panic!("affinity mask unreadable"),
///     Err(_) => unreachable!(),
/// }
/// ```
pub fn affinity_mask() -> Result<Vec<CoreId>, AffinityError> {
    #[cfg(target_os = "linux")]
    {
        let set = crate::pin::read_here().ok_or(AffinityError::Unreadable)?;
        let mut buf = [0u16; crate::cpulist::MAX_CPUS];
        let n = crate::pin::cpus(&set, &mut buf);
        if n == 0 {
            return Err(AffinityError::Unreadable);
        }
        Ok(buf[..n]
            .iter()
            .map(|&cpu| CoreId::new(usize::from(cpu)))
            .collect())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(AffinityError::Unsupported)
    }
}
