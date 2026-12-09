//! Phase marks, for attributing a prover's cost to the phase that paid it.
//! [`mark`] names a boundary in a long-running routine (`"level.commit"`,
//! `"level.lincheck"`) and calls a handler a measurement binary installed
//! once, or does nothing when none is. The engines name their phases; the
//! measurement program decides what a name is worth (an allocator, a timer,
//! a counter). A mark touches no data, sends nothing and reads nothing: it
//! takes a `&'static str` and returns `()`, so no placement of one can
//! change a transcript, a wire or a claim. Unmarked, the cost is one atomic
//! load a phase.

use std::sync::OnceLock;

/// The installed handler, if any (a plain `fn`: no allocation, a plain
/// indirect call).
static HANDLER: OnceLock<fn(&'static str)> = OnceLock::new();

/// Install the phase handler, once per process. A second call is ignored
/// (the first installer wins) and returns `false`.
pub fn install(f: fn(&'static str)) -> bool {
    HANDLER.set(f).is_ok()
}

/// Mark a phase boundary; a no-op when nothing is installed. A mark opens
/// the phase it names, so a handler attributes to a label what is spent
/// until the next mark; a routine closes its last phase with a mark after
/// it (`"….end"`).
#[inline]
pub fn mark(label: &'static str) {
    #[cfg(any(test, feature = "testing"))]
    crate::testing::tamper::on_mark(label);
    #[cfg(any(test, feature = "testing"))]
    crate::trace::on_mark(label);
    if let Some(f) = HANDLER.get() {
        f(label);
    }
}
