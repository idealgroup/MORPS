//! Ligero's layout constructor on the PCS mode markers
//! (`docs/pcs-interface.md` §5): the bodies in `ligero/` read `Layout`
//! fields and name nothing from this module
//! (`morps-pcs/tests/mode_stays_at_the_boundary.rs`).

use crate::zk::Layout;
use morps_artifact::mode::{Hiding, OpeningMode, Plain};

/// A PCS mode: the layout constructor a caller's type names, on the
/// markers; the protocol never sees a mode.
pub trait Mode: OpeningMode {
    /// The layout for a witness grid of `rows × wit_cols` cells opened at
    /// `n_queries` positions in a `2^log_domain` domain. `n_queries` sizes the
    /// query-padding block under [`Hiding`] and is ignored under [`Plain`].
    fn layout(rows: usize, wit_cols: usize, log_domain: usize, n_queries: usize) -> Layout;

    /// The witness row count a shape over a `2^k0` row cube prefers when the
    /// caller has not pinned one ([`crate::Shape::ligero`]): `2^k0 − 1` under
    /// [`Hiding`], whose random row brings the committed count to `2^k0`;
    /// `2^k0` under [`Plain`].
    ///
    /// [`crate::Shape::search_for`] does not call it: a region search already
    /// has a row count, and `ligero::layout::committed_rows` pads a ragged
    /// count to the half-cube condition.
    fn preferred_rows(k0: usize) -> usize;

    /// How many committed rows this mode's layout adds past the witness's
    /// `p_rows + l_rows`: the random row and any zero pad rows under
    /// [`Hiding`], none under [`Plain`].
    fn extra_rows() -> std::ops::RangeInclusive<usize>;

    /// The least row-cube dimension `ν` a shape of this mode may fold to:
    /// the mask support's `MIN_MASK_NU` under [`Hiding`]
    /// (`docs/zk-lincheck.md` §4.4), 0 under [`Plain`].
    const MIN_NU: usize;

    /// Whether a shape search may commit `n_cols` columns. The row `ū`
    /// fills whole `UBar` messages (`docs/zk-lincheck.md` §5 D1): a
    /// [`Hiding`] layout rounds its query padding to get there, so any
    /// width; a [`Plain`] layout's `K` is its committed width, so a
    /// multiple of `ROW_CHUNK`.
    fn admits_cols(n_cols: usize) -> bool;
}

impl Mode for Plain {
    fn layout(rows: usize, wit_cols: usize, log_domain: usize, _n_queries: usize) -> Layout {
        Layout::plain(rows, wit_cols, log_domain)
    }
    fn preferred_rows(k0: usize) -> usize {
        1usize << k0
    }
    fn extra_rows() -> std::ops::RangeInclusive<usize> {
        0..=0
    }
    const MIN_NU: usize = 0;
    fn admits_cols(n_cols: usize) -> bool {
        n_cols.is_multiple_of(crate::ligero::layout::ROW_CHUNK)
    }
}

impl Mode for Hiding {
    fn layout(rows: usize, wit_cols: usize, log_domain: usize, n_queries: usize) -> Layout {
        Layout::hiding(rows, wit_cols, log_domain, n_queries)
    }
    fn preferred_rows(k0: usize) -> usize {
        (1usize << k0) - 1
    }
    fn extra_rows() -> std::ops::RangeInclusive<usize> {
        1..=usize::MAX
    }
    const MIN_NU: usize = crate::ligero::layout::MIN_MASK_NU;
    fn admits_cols(_: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hooks are the layouts': the salt each constructor puts on a leaf
    /// and the rows it adds past the witness's.
    #[test]
    fn the_hooks_are_the_layouts() {
        fn check<M: Mode>() {
            for rows in [4usize, 8, 5, 6] {
                let l = M::layout(rows, 64, 10, 4).with_p_rows(rows - 1);
                assert_eq!(l.salt_bytes, M::SALT_BYTES, "{}", std::any::type_name::<M>());
                assert!(M::extra_rows().contains(&(l.n_rows - rows)), "{}: {} rows over {rows}", std::any::type_name::<M>(), l.n_rows);
            }
        }
        check::<Plain>();
        check::<Hiding>();
    }
}
