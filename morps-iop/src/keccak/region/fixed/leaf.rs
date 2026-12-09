use morps_core::F128;
use morps_core::sym::Leaf;
use morps_field::ZipEq;

use crate::keccak::layout::STATE_VARS;
use crate::keccak::region::Accessor;
use crate::keccak::region::layout::HashLayout;
use morps_cart::affine::{contraction_param, read_contraction_param};

use super::prove::contract;
use super::spec::{FixedClaimSpec, try_specs};
use super::vectors::{FixedVector, n_vectors};

// ------------------------------------------------- the claims themselves

/// A deferred vector's leaf (`docs/transcript.md` rule 3): the
/// vector's column contracted against one fixed-bytes weight — the box
/// `high` at `ρ_high` times the kind's cut map `pieces` at `ρ_low`
/// (`contract`). The vector is declared by its content hash
/// ([`Leaf::matrix`]).
///
/// A per-block vector's leaf is its claim's whole value, over the claim's
/// own box. A tensor vector's is `C̃(ρ_low)`: the same contraction over a
/// box of one instance inside the tensor's rows ([`Accessor`] with no
/// fields), taking no `ρ_high`.
///
/// Inputs are `ρ_low ‖ ρ_high`, one output. The param is
/// `[cut_lg, n_pieces]`, then each piece and the box, each as
/// `[bits, offset, n_fields]` followed by `[lo, extent, lg, stride]` per
/// field. The column's index is `high ‖ low`.
pub struct FixedLeaf<'a> {
    /// The vector, the leaf's context.
    pub vector: &'a FixedVector,
    /// The cut axis's width: `ρ_low`'s coordinates.
    pub cut_lg: usize,
    /// The kind's cut map, as in-block accessors over the cut axis.
    pub pieces: Vec<Accessor>,
    /// The instance box, over the instance axis.
    pub high: Accessor,
}

impl Leaf for FixedLeaf<'_> {
    fn id(&self) -> &'static str {
        "keccak.fixed_contract"
    }
    fn param(&self) -> Vec<F128> {
        contraction_param(self.cut_lg, self.pieces.iter().map(|p| &**p), &self.high)
    }
    fn matrix(&self) -> Option<[u8; 32]> {
        Some(self.vector.digest)
    }
    fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        assert_eq!(inputs.len(), self.cut_lg + self.high.local_bits(), "keccak.fixed_contract: rho_low then rho_high");
        let (low, high) = inputs.split_at(self.cut_lg);
        vec![contract(self.vector, &[(self.high.clone(), high.to_vec())], &self.pieces, low)]
    }
}

impl<'a> FixedLeaf<'a> {
    /// The leaf a recorded call names, rebuilt from its `param` over `vector`:
    /// the inverse of [`Leaf::param`].
    ///
    /// # Errors
    ///
    /// If `param` is not a cut width, a piece count, that many accessors and a
    /// box, an accessor is not one ([`read_contraction_param`]), a piece reads past
    /// a block or its cut axis, or the table's index is wider than the
    /// vector's.
    pub fn of_call(vector: &'a FixedVector, param: &[F128]) -> Result<Self, String> {
        let at = |e: String| format!("keccak.fixed_contract: {e}");
        let (cut_lg, pieces, high) = read_contraction_param(param).map_err(at)?;
        let (accessors, high): (Vec<Accessor>, Accessor) = (pieces.into_iter().map(Accessor::from).collect(), high.into());
        // [`Self::table`]'s reads: a piece's cells index a block, its local
        // index the cut axis, and the index `low ‖ high` the vector's.
        if accessors.iter().any(|p| p.bits > STATE_VARS || p.local_bits() > cut_lg) {
            return Err(format!("keccak.fixed_contract: a piece past a block or its {cut_lg}-bit cut axis"));
        }
        if cut_lg.checked_add(high.local_bits()).is_none_or(|nu| nu > vector.lg) {
            return Err(format!("keccak.fixed_contract: a {cut_lg}-bit cut and a box wider than the vector's {} bits", vector.lg));
        }
        Ok(Self { vector, cut_lg, pieces: accessors, high })
    }
}

impl FixedLeaf<'_> {
    /// The contraction as a table: the vector pulled back through the call's
    /// accessors, `g(l ‖ h) = Σ_p f(box(h) ‖ piece_p(l))`, index
    /// `l + 2^cut_lg·h`, as a one-column matrix
    /// (`docs/recursion.md` §4.1). [`Leaf::eval`] is
    /// `g̃(ρ_low ‖ ρ_high)`. `F₂`-valued, so held as bits
    /// ([`morps_sumcheck::matrix::BitColumn`]).
    pub fn table(&self) -> morps_sumcheck::matrix::BitColumn {
        let mut bits = morps_core::bits::Bits::zeros(1 << (self.cut_lg + self.high.local_bits()));
        for (h_local, h_flat) in self.high.cells() {
            let row = self.vector.block_at(h_flat);
            for (l_local, cell) in self.pieces.iter().flat_map(Accessor::cells) {
                if row.get(cell) {
                    bits.flip(l_local | (h_local << self.cut_lg));
                }
            }
        }
        morps_sumcheck::matrix::BitColumn::new(bits)
    }
}

/// Each deferred vector's spec, in [`vectors`](super::vectors())' order: the first that
/// names it, whose box its leaf is over.
pub(super) fn vector_specs(specs: &[FixedClaimSpec], n: usize) -> Result<Vec<&FixedClaimSpec>, String> {
    (0..n).map(|k| specs.iter().find(|s| s.vector == Some(k)).ok_or_else(|| format!("deferred vector {k} is claimed by no spec"))).collect()
}

/// Each deferred vector's leaf, in [`vectors`](super::vectors())' order, with its spec
/// ([`vector_specs`]). A tensor vector's box is one instance, the spec's
/// first ([`FixedLeaf`]); a per-block vector's is the spec's own.
pub(super) fn fixed_leaves<'a, 's>(specs: &'s [FixedClaimSpec], file: &'a [FixedVector]) -> Result<Vec<(FixedLeaf<'a>, &'s FixedClaimSpec)>, String> {
    if file.len() != n_vectors(specs) {
        return Err(format!("a file of {} for {} deferred vectors", file.len(), n_vectors(specs)));
    }
    let firsts = vector_specs(specs, file.len())?;
    file.iter()
        .zip_eq(firsts)
        .map(|(vector, s)| {
            let high = if s.kind.per_block() {
                s.high.clone()
            } else {
                let (_, h0) = s.high.cells().next().ok_or_else(|| format!("{}: an empty box", s.name()))?;
                Accessor::new(s.high.bits, h0, Vec::new())?
            };
            Ok((FixedLeaf { vector, cut_lg: s.cut_lg(), pieces: s.pieces.clone(), high }, s))
        })
        .collect()
}

/// The contraction each deferred vector of `file` is read through on
/// `layout`, in [`vectors`](super::vectors())' order: its leaf's param ([`FixedLeaf`]), as a
/// level's tape records it. A function of the shape alone.
///
/// # Errors
///
/// If the layout is not an opening's ([`try_specs`]), or `file` is not
/// its vectors.
pub fn contraction_params(layout: &HashLayout, file: &[FixedVector]) -> Result<Vec<Vec<F128>>, String> {
    let specs = try_specs(layout).map_err(|e| format!("fixed: {e}"))?;
    let n = n_vectors(&specs);
    if file.len() != n {
        return Err(format!("fixed: a file of {} for {n} deferred vectors", file.len()));
    }
    Ok(fixed_leaves(&specs, file)?.iter().map(|(leaf, _)| leaf.param()).collect())
}

/// Group `g`'s framing vector's leaf ([`super::Kind::Framing`]): the one `c` reads
/// the transcript's lane 16 through (`docs/hash-layout.md` §8.2,
/// `crate::keccak::dense::constant_mle`), at the point
/// `crate::keccak::dense::DenseLayout::framing_point` takes off a claim on
/// `X`.
///
/// # Errors
///
/// As [`contraction_params`].
pub fn framing_leaf<'a>(layout: &HashLayout, file: &'a [FixedVector], g: usize) -> Result<FixedLeaf<'a>, String> {
    let specs = try_specs(layout).map_err(|e| format!("fixed: {e}"))?;
    fixed_leaves(&specs, file)?
        .into_iter()
        .find_map(|(leaf, s)| (s.kind == super::Kind::Framing && s.group == g).then_some(leaf))
        .ok_or_else(|| "fixed: a layout with no framing claim".to_string())
}
