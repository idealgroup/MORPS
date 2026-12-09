//! **An application's rows** (`docs/business-logic.md` §3, §4): the
//! constraints a proof holds of its own state transition, as more rows of
//! the system its SC consumer checks.
//!
//! A row is `(A z)(B z) + C z` as every other is, over the bits of the
//! application's hash tiles, the constant one, the proof's own public
//! state and its network parameters, so it reads nothing of the child's `Aux` and `V` holds none of it:
//! every entry is one of `R`'s, written in bit form
//! ([`Views::raw`](super::Views::raw), §3.3). The block of `2^lg_t` slots
//! sits at [`AppRows::base`] (§3.1); the one-hot selector is bits of
//! `App.Preimages` from [`AppRows::weight_at`], and with more than one
//! transition the last slot is the header's (§4.3).
//!
//! The shape is the artifact's ([`Application`],
//! `docs/verifier-artifact-format.md` §10.5). The entries are keygen's input;
//! after it, they are `R`'s ([`ScShape::app_terms`](crate::recursion::sc::ScShape::app_terms)).

use morps_artifact::artifact::Application;
use morps_core::F128;
use morps_iop::keccak::region::layout::APP_BIT_LG;

use super::View;

/// **What an application's row reads.** Its order is `R`'s column order
/// ([`RestShape::atom_col`](super::RestShape::atom_col)): the entries,
/// sorted by atom, reach `R`'s bit form sorted, which its builder takes in
/// one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Atom {
    /// The constant one.
    One,
    /// Network parameter element `i < n_π` of the proof's public input
    /// (`docs/network-parameters.md` §2.4).
    Param(u8),
    /// Element `i < 2` of the proof's own public state.
    Own(u8),
    /// A bit of `App.Preimages`: local index `bit + 2^10·hash`.
    Preimage(u32),
    /// A bit of `App.Digests`: local index `bit + 2^8·hash`.
    Digest(u32),
    /// A bit of `App.ChildState`: local index `bit + 2^8·child`.
    ChildState(u32),
}

/// One coefficient of one view of one row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppEntry {
    /// `A`, `B` or `C`.
    pub view: View,
    /// `j + t·2^lg_rows`.
    pub row: u32,
    /// The atom.
    pub atom: Atom,
    /// The coefficient.
    pub coef: F128,
}

/// **What an entry of an application's row reads** in `R`
/// ([`ScShape::app_terms`](crate::recursion::sc::ScShape::app_terms)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppRead {
    /// One atom: a bit-form entry ([`Views::raw`](super::Views::raw)).
    Atom(Atom),
    /// The 128-bit element whose bit zero is this tile atom, read whole: a
    /// field-form entry at power zero, the same as `v·β_u` on its bit `u`
    /// ([`Views::with_raw_folded`](super::Views::with_raw_folded)).
    Element(Atom),
}

/// **One entry of an application's row as `R` holds it**: a view, the row
/// `j + t·2^lg_rows`, what it reads and the coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppTerm {
    /// `A`, `B` or `C`.
    pub view: View,
    /// `j + t·2^lg_rows`.
    pub row: u32,
    /// An atom, or a whole element.
    pub read: AppRead,
    /// The coefficient.
    pub coef: F128,
}

impl From<&AppEntry> for AppTerm {
    fn from(e: &AppEntry) -> Self {
        Self { view: e.view, row: e.row, read: AppRead::Atom(e.atom), coef: e.coef }
    }
}

/// **An application's constraints**, as a builder states them in bit form
/// (`docs/business-logic.md` §3.3): keygen's input.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AppRows {
    /// Its shape, as an artifact records it ([`Application::NONE`] with no
    /// application: no rows, no hashes).
    pub shape: Application,
    /// The rows' entries, sorted and each `(view, row, atom)` once.
    pub entries: Vec<AppEntry>,
}

impl AppRows {
    /// Its entries as [`crate::recursion::app::transition_holds`] reads
    /// them, each an atom's.
    pub fn terms(&self) -> impl Iterator<Item = Result<AppTerm, String>> + '_ {
        self.entries.iter().map(|e| Ok(AppTerm::from(e)))
    }

    /// The application of `shape` with no entries: what a setup holds, whose
    /// rows are `R`'s ([`ScShape::app_terms`](crate::recursion::sc::ScShape::app_terms)).
    pub fn of_shape(shape: Application) -> Self {
        Self { shape, entries: Vec::new() }
    }

    /// The first bit of the one-hot weight in `App.Preimages`: bit 0 of the
    /// last hash's payload, a multiple of `2^lg_t`; meaningless at `lg_t =
    /// 0`, where no weight is read.
    pub fn weight_at(&self) -> u32 {
        self.shape.hashes.saturating_sub(1) << APP_BIT_LG
    }

    /// `log₂` of the block the rows fill: `2^lg_t` slots, the last, with
    /// more than one, the header's, whose rows hold whichever transition
    /// runs (`docs/business-logic.md` §4.3).
    pub fn lg_block(&self) -> u32 {
        self.shape.lg_rows + self.shape.lg_t
    }

    /// **Whether the header's rows are checked alone**
    /// (`docs/business-logic.md` §10): no row index holds a row of the
    /// header's slot and of another, and some row index holds no row of any
    /// slot. Rows at one index are checked only in their weighted sum; an
    /// index with no row is where a constant could not hide beside the ties'.
    pub fn header_alone(&self) -> bool {
        let Application { lg_rows, lg_t, .. } = self.shape;
        let (n, header) = (1usize << lg_rows, (1u32 << lg_t) - 1);
        // Bit 0: a row of the header's slot at this index; bit 1: another's.
        let mut used = vec![0u8; n];
        for e in &self.entries {
            used[e.row as usize & (n - 1)] |= if lg_t > 0 && e.row >> lg_rows == header { 1 } else { 2 };
        }
        used.iter().all(|&u| u != 3) && used.contains(&0)
    }

    /// The block's first row past the `end` of the child verifier's rows:
    /// the next power of two, so the row variables are the child's cube's plus
    /// one whatever the child's rows fill of it. A child a keygen step grew
    /// past a neighbour's rows cannot then leave a parent with fewer row
    /// variables than the claims it hosts.
    pub fn base(&self, end: u32) -> u32 {
        end.next_power_of_two().max(1u32 << self.lg_block())
    }
}
