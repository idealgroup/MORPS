use super::*;

// ------------------------------------------------------------- the errors

/// **Why a level does not lay out** ([`Layout::laid`]): a grid too small
/// for it, which a larger shape cures, or any other refusal, which none does.
/// A shape search tells the two apart, growing the grid on the first and
/// reporting the second.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// The layout needs more committed elements than the grid has.
    Grid {
        /// The elements the layout uses ([`Layout::n_cells`]).
        needs: usize,
        /// The grid's.
        grid: usize,
    },
    /// The level refuses to lay out at any grid: its configuration, its
    /// hosting, or its statement; the text is for a human.
    Refused(String),
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LayoutError::Grid { needs, grid } => write!(f, "the level needs {needs} cells, the grid has {grid}"),
            LayoutError::Refused(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for LayoutError {}

// ------------------------------------------------------------- the witness

/// The witness block, allocated ahead of the element regions it is laid out
/// with (bits first, `docs/packing-field.md` §2), aligned so that its
/// coordinates are a suffix of the global index.
pub(super) fn witness_block(regions: &mut Regions, nu_wit: usize) -> Span {
    assert!(nu_wit >= LOG_PACKING);
    regions.aligned(nu_wit as u32)
}
