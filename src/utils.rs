//! Internal parallelism helpers gated on the `parallel` Cargo feature.

/// Execute two closures, running in parallel on Rayon when the `parallel` feature is enabled
/// and sequentially otherwise.
#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn join<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    rayon::join(oper_a, oper_b)
}

/// Execute two closures sequentially when the `parallel` feature is disabled.
#[cfg(not(feature = "parallel"))]
#[inline]
pub(crate) fn join<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
where
    A: FnOnce() -> RA,
    B: FnOnce() -> RB,
{
    (oper_a(), oper_b())
}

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
