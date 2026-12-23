//! Internal parallelism helpers gated on the `parallel` Cargo feature.

/// Number of worker threads available in the active pool (`1` when `parallel` is disabled).
#[inline]
pub(crate) fn current_num_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads().max(1)
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}
