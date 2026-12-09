//! **The prover's honesty scope**: a scope in which a prover is run over a
//! false statement **on purpose**, and the prover's own honesty checks
//! ([`honest_assert!`](crate::honest_assert),
//! [`honest_assert_eq!`](crate::honest_assert_eq)) stand down. Library code
//! reads it (a chain's fillers, `docs/setup-phase.md` §3.3); tests reach it
//! through `crate::testing` too.

use std::cell::Cell;

thread_local! {
    /// How many [`dishonest`] scopes this thread is inside.
    static DISHONEST: Cell<u32> = const { Cell::new(0) };
}

/// **Run `f` as a dishonest prover**: on this thread, inside `f`, the
/// prover-side honesty checks ([`honest_assert!`](crate::honest_assert),
/// [`honest_assert_eq!`](crate::honest_assert_eq) — a sum the prover
/// recomputes, a fold chain, a claim's truth, a grind it expects to clear)
/// are skipped; every other `debug_assert!` still runs, and so does every
/// check outside the scope. A caller that proves a false statement on
/// purpose declares it here, so a build with `debug-assertions` reaches
/// the verifier with the lie instead of stopping at the prover: the
/// tamper harness's `tamper::lie`, the tests that hand a prover a false
/// witness, and a chain's fillers (`docs/setup-phase.md` §3.3). Scopes nest, and a panic unwinds out of one.
///
/// Thread-local: a check on a pool thread (`rayon`) does not see it, so an
/// honesty check belongs on the thread that drives the prover.
pub fn dishonest<T>(f: impl FnOnce() -> T) -> T {
    let _scope = Dishonest::enter();
    f()
}

/// [`dishonest`]'s scope as a guard: entered by [`Dishonest::enter`], left
/// when dropped.
#[must_use = "the scope ends when the guard is dropped"]
pub struct Dishonest(());

impl Dishonest {
    /// Enter a dishonest scope on this thread.
    pub fn enter() -> Self {
        DISHONEST.with(|d| d.set(d.get() + 1));
        Self(())
    }
}

impl Drop for Dishonest {
    fn drop(&mut self) {
        DISHONEST.with(|d| d.set(d.get() - 1));
    }
}

/// Whether this thread is outside every [`dishonest`] scope: what the
/// prover's honesty checks consult.
pub fn honest() -> bool {
    DISHONEST.with(|d| d.get() == 0)
}

/// **A prover's honesty check**: `debug_assert!`, skipped inside a
/// [`dishonest`] scope. For a check that holds
/// only when the statement the prover was handed is true; a check of the
/// prover's own arithmetic, which holds whatever it is handed, stays a
/// plain `debug_assert!`.
#[macro_export]
macro_rules! honest_assert {
    ($($arg:tt)*) => {
        if cfg!(debug_assertions) && $crate::honesty::honest() {
            assert!($($arg)*);
        }
    };
}

/// [`honest_assert!`] as `debug_assert_eq!`.
#[macro_export]
macro_rules! honest_assert_eq {
    ($($arg:tt)*) => {
        if cfg!(debug_assertions) && $crate::honesty::honest() {
            assert_eq!($($arg)*);
        }
    };
}
