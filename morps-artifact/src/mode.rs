//! The modes, as markers: the PCS mode a verifier reads the salt of
//! ([`OpeningMode`], [`Plain`], [`Hiding`]; docs/pcs-interface.md §5) and
//! the pure-pad mode a level's artifact is read in ([`PadMode`], [`Pads`],
//! [`Clear`]; docs/zk-pads.md §8). Ligero's layout constructor on the PCS
//! markers is `morps_pcs::mode::Mode`.
//!
//! A PCS marker gates construction only: a hiding layout has a mask
//! region, a plain one the same layout with that region empty, and the
//! bodies in `ligero/` read `Layout` fields and name nothing from this
//! module (`morps-pcs/tests/mode_stays_at_the_boundary.rs`).

/// What a verifier reads of an opening's mode: the salt on each leaf.
/// Implemented by the two zero-sized markers [`Plain`] and [`Hiding`].
pub trait OpeningMode: 'static + Copy + std::fmt::Debug {
    /// Bytes of salt on each Merkle leaf: the layout's `Layout::salt_bytes`,
    /// which L10 ties to the tape's `QuerySet::salted`.
    const SALT_BYTES: usize;
}

/// The empty mask region: no `Z₁`/`Z₂`, no pad block, no random row, no
/// query-padding block and no leaf salts; the witness grid committed as it
/// stands. Everything else (encoder, codeword, cap, ring-switch message, row
/// sumcheck, twist terminal, `ū`, grind, queries) is the same protocol over
/// a shorter message (`plain_and_hiding_share_one_verifier`). Not hiding:
/// two commitments to one witness are equal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plain;

/// The mask region: the two mask columns `Z₁`/`Z₂`, the 128-cell pad block
/// (127 uniform cells and `ζ`), the uniform random row, the aligned
/// query-padding block, and a 16-byte salt per Merkle leaf
/// (`docs/zk-lincheck.md` §1–§2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hiding;

impl OpeningMode for Plain {
    const SALT_BYTES: usize = 0;
}

impl OpeningMode for Hiding {
    const SALT_BYTES: usize = morps_hash::SALT_BYTES;
}

/// **A pure-pad mode** (`docs/zk-pads.md` §8): the PCS mode it opens over, the
/// pad scale its compiled tape is read at, and its magic. How it draws its
/// pads is the driver's (`morps_snark::Draw`).
/// Everything else — the schedule, the compiled tape's structure, the
/// layout's numbering — is one for both modes.
pub trait PadMode: Copy + Default + std::fmt::Debug + 'static {
    /// The PCS mode the level opens over.
    type Pcs: OpeningMode;
    /// The pad scale ([`morps_core::sym::Unit`] or [`morps_core::sym::Zero`]): the coefficient a
    /// pad slot carries in the padded meaning (§3.3), and whether the
    /// pads, the free cells and the system run are committed at all.
    type Scale: morps_core::sym::PadScale;
    /// The magic its artifact opens with (`morps_core::artifact::MAGIC`, `morps_core::artifact::CLEAR_MAGIC`).
    const MAGIC: [u8; 8];
}

/// **A pure-pad mode as a value**: what a group of a level part records of
/// its children's mode (`docs/verifier-artifact-format.md` §10, L16), and
/// what a family's admission holds against the children's artifact's magic
/// (F6), and what the decider holds of an admitted artifact's magic
/// (`docs/mixed-modes.md` §3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModeTag {
    /// [`Pads`], `u32` 0.
    Pads,
    /// [`Clear`], `u32` 1.
    Clear,
}

impl ModeTag {
    /// The level part's `u32` of this mode.
    pub fn word(self) -> u32 {
        match self {
            Self::Pads => 0,
            Self::Clear => 1,
        }
    }

    /// The mode of a level part's `u32`, if it is one.
    pub fn of_word(w: u32) -> Option<Self> {
        match w {
            0 => Some(Self::Pads),
            1 => Some(Self::Clear),
            _ => None,
        }
    }

    /// The mode whose magic an artifact's `bytes` open with, if one's: what
    /// a family's role no group names is decoded at.
    pub fn of_magic(bytes: &[u8]) -> Option<Self> {
        [(Self::Pads, Pads::MAGIC), (Self::Clear, Clear::MAGIC)].into_iter().find(|(_, m)| bytes.starts_with(m)).map(|(t, _)| t)
    }

    /// The mode whose opening salts its leaves exactly when `salted`: what a
    /// child's query set says of its mode (L10 ties the two).
    pub fn of_salted(salted: bool) -> Self {
        if salted { Self::Pads } else { Self::Clear }
    }
}

/// The padded level: `MORPSA20`, `Pcs<Hiding>`, every pad uniform and at
/// coefficient one (`docs/zk-pads.md` §2).
#[derive(Clone, Copy, Debug, Default)]
pub struct Pads;

impl PadMode for Pads {
    type Pcs = Hiding;
    type Scale = morps_core::sym::Unit;
    const MAGIC: [u8; 8] = morps_core::artifact::MAGIC;
}

/// The clear twin (`docs/zk-pads.md` §8): `MORPSC20`, `Pcs<Plain>`, the same
/// schedule and system at zero pads; nothing placed but the block.
#[derive(Clone, Copy, Debug, Default)]
pub struct Clear;

impl PadMode for Clear {
    type Pcs = Plain;
    type Scale = morps_core::sym::Zero;
    const MAGIC: [u8; 8] = morps_core::artifact::CLEAR_MAGIC;
}
