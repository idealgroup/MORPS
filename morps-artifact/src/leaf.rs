//! This crate's leaf and formulas: the opening's public precomputations,
//! the leaf `pcs.row_mle` under its registry name
//! (`docs/verifier-artifact-format.md` §7), which closes over the proof's
//! row and so is supplied ([`RowLeaves`]), and the formulas the tape records
//! as its nodes (§4.1: [`OrbitCheck`], [`PHat`]). `morps_iop::keccak::leaf`
//! is the chain's counterpart.

use std::sync::OnceLock;

use morps_cart::Builder;
use morps_cart::affine::Ops;
use morps_core::leaf::{LINEAR_MAP, LeafKind, Role};
use morps_core::sym::{Formula, Leaf, LinearMap};
use morps_field::{F128, ZipEq, eq_table};

/// `pcs.row_mle`'s id.
pub const ROW_MLE: &str = "pcs.row_mle";

/// Every registry id this crate's calls name and what each is to the
/// extraction (`morps_core::leaf`): `pcs.row_mle`, a scalar the parent
/// sends, not a matrix context, the row `ū`'s extension at the column point
/// built from the proof's `ū` (`RowMle::laid`). Retired ids are never reused
/// (`docs/verifier-artifact-format.md` §7.2).
pub const KINDS: &[LeafKind] = &[LeafKind { id: ROW_MLE, role: Some(Role::Parent), shape: None }];

/// Every registry id this crate implements ([`KINDS`]), so a validator can
/// refuse an unknown id at decode.
#[cfg(any(test, feature = "testing"))]
pub const IDS: [&str; KINDS.len()] = {
    let mut ids = [""; KINDS.len()];
    let mut i = 0;
    while i < KINDS.len() {
        ids[i] = KINDS[i].id;
        i += 1;
    }
    ids
};

// ------------------------------------------------- the opening's row half

/// The orbit derivation, a formula: `Σ_{1≤i<128} t_i^{2^{-i}}` on the 127
/// sent orbit values (`docs/packing-field.md` §3), the batch's bit part less
/// `t_0`, from which the verifier derives the field part as `v + out`
/// (`docs/zk-lincheck.md` §3.2). F₂-linear in the bits of its inputs: a
/// chain of squares, linear over the bits, recorded as the tape's nodes; its
/// inputs are clear reads, so no squared message is a hidden degree.
pub struct OrbitCheck;

/// **One piece of the row's lane map**: live cube columns `col .. col + len`
/// hold the row's elements `elem .. elem + len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    /// The first cube column.
    pub col: u64,
    /// The row element it holds.
    pub elem: u64,
    /// How many.
    pub len: u64,
}

/// `pcs.row_mle`: `ũ(ξ)`, the multilinear extension of the row `ū` at the
/// column point `ξ` (`docs/zk-lincheck.md` §3.3). The row is laid on the
/// column cube by the lane map its param states (live column `c` holds
/// `ū_{phys(c)}`, idle and past-the-end columns zero), so
/// `ũ(ξ) = Σ_c eq(ξ, c)·row[c]` over `2^{ν_c}` columns.
///
/// Its context is per-proof (`ū`): a native verifier answers from the
/// proof, a recursive one takes the output as a claim on the child's row
/// (`docs/recursion.md` §3.5).
///
/// `param = [ν_c, (col, elem, len)…]` ([`Piece`]). Inputs: `ξ`, LSB-first,
/// `ν_c` coordinates. One output.
#[derive(Clone, Debug)]
pub struct RowMle {
    pub(super) row: Vec<F128>,
    pub(super) nu_cols: usize,
    pub(super) pieces: Vec<Piece>,
}

impl RowMle {
    /// The leaf a call's `param` states over `u_bar` ([`row_pieces`]).
    ///
    /// # Errors
    ///
    /// As [`row_pieces`] over `u_bar`'s length.
    pub fn from_param(param: &[F128], u_bar: &[F128]) -> Result<Self, String> {
        let (nu_cols, pieces) = row_pieces(param, u_bar.len())?;
        Ok(Self::laid(nu_cols, pieces, u_bar))
    }

    /// `u_bar` laid on the `2^nu_cols` column cube by `pieces`.
    pub fn laid(nu_cols: usize, pieces: Vec<Piece>, u_bar: &[F128]) -> Self {
        let mut row = vec![F128::ZERO; 1usize << nu_cols];
        for p in &pieces {
            for i in 0..p.len as usize {
                row[p.col as usize + i] = u_bar.get(p.elem as usize + i).copied().unwrap_or(F128::ZERO);
            }
        }
        Self { row, nu_cols, pieces }
    }

    /// The row on the column cube, `2^{ν_c}` entries.
    pub fn row(&self) -> &[F128] {
        &self.row
    }
}

/// **`pcs.row_mle`'s param read** (`docs/verifier-artifact-format.md` §7.1,
/// §11 L11): `ν_c` and the pieces, which must be ascending and disjoint in
/// their columns, each nonempty, each inside a row of `n_row` elements, and
/// end in the cube's top half: `ν_c = ⌈log₂ end⌉`, the last piece's end.
///
/// # Errors
///
/// A param that is not `1 + 3k` entries or breaks a rule above.
pub fn row_pieces(param: &[F128], n_row: usize) -> Result<(usize, Vec<Piece>), String> {
    let err = |what: &str| format!("pcs.row_mle's param: {what}");
    let (nu, rest) = param.split_first().ok_or_else(|| err("empty"))?;
    let (triples, []) = rest.as_chunks::<3>() else {
        return Err(err("not ν_c then (col, elem, len) triples"));
    };
    let n = |x: &F128| u64::try_from(x.to_u128()).ok().filter(|&v| v < 1 << 40).ok_or_else(|| err("a field past 2^40"));
    let mut pieces: Vec<Piece> = Vec::with_capacity(triples.len());
    for [col, elem, len] in triples {
        let p = Piece { col: n(col)?, elem: n(elem)?, len: n(len)? };
        if p.len == 0 || p.elem + p.len > n_row as u64 || pieces.last().is_some_and(|q| q.col + q.len > p.col) {
            return Err(err("a piece empty, past the row, or not after the one before"));
        }
        pieces.push(p);
    }
    let end = pieces.last().map_or(0, |p| p.col + p.len);
    let nu_cols = n(nu)? as usize;
    if end == 0 || nu_cols != morps_core::mle::log2_ceil(end as usize) as usize {
        return Err(err("ν_c is not the cube the pieces end in"));
    }
    Ok((nu_cols, pieces))
}

impl Leaf for RowMle {
    fn id(&self) -> &'static str {
        "pcs.row_mle"
    }
    fn param(&self) -> Vec<F128> {
        let mut out = vec![F128::from_u128(self.nu_cols as u128)];
        out.extend(self.pieces.iter().flat_map(|p| [p.col, p.elem, p.len]).map(|v| F128::from_u128(v.into())));
        out
    }
    fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        assert_eq!(inputs.len(), self.nu_cols, "pcs.row_mle: ξ is the ν_c column coordinates");
        let eq = eq_table(inputs);
        vec![eq.iter().zip_eq(&self.row).fold(F128::ZERO, |a, (e, u)| a + *e * *u)]
    }
}

/// **`P̂`'s rows at the point**, a formula (`docs/verifier-artifact-format.md`
/// §4.1): the batch's row cells contracted at `(y, α, ξ)`,
/// `Σ_t g_t·eq(y, b_t)·eq(α, x_t)·eq(ξ, j_t)`, one term a row cell. A native
/// verifier evaluates it at the field; a recording records it as the
/// tape's nodes, which a parent writes out as its own gates.
///
/// Inputs: `y ‖ α ‖ ξ`, each LSB-first, then the terms' coefficients
/// `g_0 … g_{T−1}`. One output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PHat {
    /// `(batch index, row, cube column)`, one a term.
    cells: Vec<(usize, usize, usize)>,
    /// `ℓ`, `ν`, `ν_c`: the point's three parts.
    dims: [usize; 3],
}

impl PHat {
    /// The contraction of the row cells `cells` (`(batch index, row, cube
    /// column)`) at a point of the three parts `dims`.
    pub fn new(dims: [usize; 3], cells: Vec<(usize, usize, usize)>) -> Self {
        Self { cells, dims }
    }

    /// Its point's length, `ℓ + ν + ν_c`.
    pub fn point_len(&self) -> usize {
        self.dims.iter().sum()
    }

    /// Its terms' count: the coefficients it takes after the point.
    pub fn terms(&self) -> usize {
        self.cells.len()
    }
}

impl Formula for PHat {
    fn name(&self) -> &'static str {
        "pcs.p_hat"
    }
    /// `Σ_t g_t·eq(y, b_t)·eq(α, x_t)·eq(ξ, j_t)`, each part's eq over the
    /// values it takes ([`sparse_eq`]), the coefficients summed a committed
    /// row at a time and the rows a batch index at a time: a run of cells in
    /// one row costs one product a cell and one a row, and a batch index one
    /// (`docs/zk-pads.md` §12.2 item 5).
    fn eval<R: Clone, O: Ops<R>>(&self, o: &O, inputs: &[R]) -> Vec<R> {
        let [ell, nu, nu_c] = self.dims;
        assert_eq!(inputs.len(), self.point_len() + self.terms(), "pcs.p_hat: the point is y ‖ α ‖ ξ, then a coefficient a term");
        let (y, rest) = inputs.split_at(ell);
        let (alpha, rest) = rest.split_at(nu);
        let (xi, coefs) = rest.split_at(nu_c);
        let sorted =
            |f: fn(&(usize, usize, usize)) -> usize| self.cells.iter().map(f).collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<usize>>();
        let (batches, rows, cols) = (sorted(|t| t.0), sorted(|t| t.1), sorted(|t| t.2));
        let (ey, ea, ex) = (sparse_eq(o, y, &batches), sparse_eq(o, alpha, &rows), sparse_eq(o, xi, &cols));
        let at = |v: &[usize], x: usize| v.binary_search(&x).expect("a value of the list");
        let mut per: std::collections::BTreeMap<(usize, usize), R> = std::collections::BTreeMap::new();
        for (&(b, x, j), g) in self.cells.iter().zip_eq(coefs) {
            let t = o.mul(g, &ex[at(&cols, j)]);
            let acc = per.entry((b, x)).or_insert_with(|| o.zero());
            *acc = o.add(acc, &t);
        }
        let mut by_batch: std::collections::BTreeMap<usize, R> = std::collections::BTreeMap::new();
        for ((b, x), s) in &per {
            let t = o.mul(s, &ea[at(&rows, *x)]);
            let acc = by_batch.entry(*b).or_insert_with(|| o.zero());
            *acc = o.add(acc, &t);
        }
        vec![by_batch.iter().fold(o.zero(), |m, (b, s)| o.add(&m, &o.mul(s, &ey[at(&batches, *b)])))]
    }
}

impl Formula for OrbitCheck {
    fn name(&self) -> &'static str {
        "pcs.orbit_check"
    }
    fn eval<R: Clone, O: Ops<R>>(&self, o: &O, inputs: &[R]) -> Vec<R> {
        assert_eq!(inputs.len(), morps_field::PACKING - 1, "pcs.orbit_check: one input per sent orbit value");
        vec![orbit_check(o, inputs)]
    }
}

/// **`eq(x, v)` for each `v` of `idx`** (ascending, each below
/// `2^{|x|}`), `x` LSB-first, by doubling down a trie from the top
/// coordinate, walked in order: an index shares every product above the
/// highest bit it differs from the one before in, and a node's two children
/// are `p·x_b` and `p + p·x_b`, one product a trie node.
pub fn sparse_eq<R: Clone, O: Ops<R>>(o: &O, x: &[R], idx: &[usize]) -> Vec<R> {
    debug_assert!(idx.windows(2).all(|w| w[0] < w[1]), "sparse_eq: the indices ascend");
    let n = x.len();
    // `val[k]`: the eq of the index's bits from `k`; `high[b]`: `val[b + 1]·x_b`
    // and the prefix it was made at.
    let mut val: Vec<R> = vec![o.one(); n + 1];
    let mut high: Vec<Option<(usize, R)>> = vec![None; n];
    let mut prev: Option<usize> = None;
    idx.iter()
        .map(|&v| {
            let from = prev.map_or(n, |p| ((usize::BITS - (p ^ v).leading_zeros()) as usize).min(n));
            for b in (0..from).rev() {
                let pre = v >> (b + 1);
                let h = match &high[b] {
                    Some((q, h)) if *q == pre => h.clone(),
                    _ => {
                        let h = o.mul(&val[b + 1], &x[b]);
                        high[b] = Some((pre, h.clone()));
                        h
                    }
                };
                val[b] = if (v >> b) & 1 == 1 { h } else { o.add(&val[b + 1], &h) };
            }
            prev = Some(v);
            val[0].clone()
        })
        .collect()
}

/// The row half's call ids: `pcs.row_mle` over the proof's `ū`, and
/// `core.linear_map` on `pcs.untwisted_duals` (one per rank-1 constraint; a
/// setup matrix, so a file-reading interpreter may answer it from its file).
#[cfg(any(test, feature = "testing"))]
pub const ROW_HALF_IDS: [&str; 2] = [ROW_MLE, LINEAR_MAP];

/// The row half's leaves: the ones a proof's `ū` and the
/// tape's params answer.
pub struct RowLeaves {
    row: RowMle,
}

impl RowLeaves {
    /// The leaves of `tape`'s row half whose row is `u_bar`, `pcs.row_mle`'s
    /// lane map its call's param ([`RowMle::from_param`]).
    ///
    /// # Errors
    ///
    /// A tape with no `pcs.row_mle` call, or a param [`row_pieces`] refuses.
    pub fn of(tape: &morps_core::trace::Tape, u_bar: &[F128]) -> Result<Self, String> {
        let call = tape.calls.iter().find(|c| c.id == ROW_MLE).ok_or("the tape makes no pcs.row_mle call")?;
        Ok(Self { row: RowMle::from_param(&call.param, u_bar)? })
    }

    /// The leaf for a call of the row half, by its id, or `None` for an id
    /// the row half does not call.
    pub fn leaf(&self, id: &str) -> Option<&dyn Leaf> {
        match id {
            ROW_MLE => Some(&self.row),
            LINEAR_MAP => Some(untwisted_duals()),
            _ => None,
        }
    }
}

/// The derivation `Σ_{i≥1} t_i^{2^{-i}}` over `t = (t_1, …, t_127)`
/// (`docs/zk-lincheck.md` §3.2): the batch's bit part less `t_0`, which the
/// residual weight carries.
///
/// `t_i` is an `L` element, so `2^{-i}` is `128 − i` squarings. The sum is
/// a Horner chain in the squaring operator, `Sq(t_127 + Sq(t_126 + ⋯ +
/// Sq(t_1)))`: 127 (add, square) steps.
///
/// F₂-linear in the bits of its inputs and not `F_{2^128}`-linear: the
/// formula [`OrbitCheck`], written once over `o`.
pub fn orbit_check<R: Clone, O: Ops<R>>(o: &O, t: &[R]) -> R {
    let mut acc = o.zero();
    for ti in t {
        acc = o.square(&o.add(&acc, ti));
    }
    for _ in t.len() + 1..morps_field::PACKING {
        acc = o.square(&acc);
    }
    acc
}

// ------------------------------------------------ the untwisted duals

/// The inverse-Frobenius duals `M[i][u] = (β_u^∨)^{2^{128−i}}`, applied to a
/// claim's 128 slot weights to give `t_i` with `κ_i[w] = t_i^{2^i}`
/// (`docs/zk-lincheck.md` §7.4). One name, one `128 × 128` matrix and
/// content hash.
pub const UNTWISTED_DUALS: &str = "pcs.untwisted_duals";

/// `M[i][u] = (β_u^∨)^{2^{128−i}}`, `i, u < 128`: the CART builtin's table
/// (`morps_cart::builtin::untwisted_duals`), the matrix the file names, row
/// by row.
fn untwisted_dual_rows() -> Vec<Vec<F128>> {
    morps_cart::builtin::untwisted_duals().chunks(morps_field::PACKING).map(<[F128]>::to_vec).collect()
}

/// The [`UNTWISTED_DUALS`] matrix as a CART file: the builtin
/// `UntwistedDuals` node (`docs/cart-format.md` §6.1), the constants of the
/// field and its packing basis.
pub fn untwisted_duals_artifact() -> Vec<u8> {
    let err = "a 128 x 128 builtin always builds";
    let log_width = morps_field::LOG_PACKING as u32;
    let mut b = Builder::new();
    let rows = b.space("out", &[("index", log_width)]).expect(err);
    let cols = b.space("in", &[("index", log_width)]).expect(err);
    let body = b.untwisted_duals();
    b.matrix(UNTWISTED_DUALS, rows, cols, &[], body).expect(err);
    b.build()
}

/// The content hash of [`UNTWISTED_DUALS`]: a constant of the code, which
/// `the_maps_are_the_matrices_they_name` holds to the file's
/// ([`untwisted_duals_artifact`]) and `the_maps_hashes_are_pinned` pins.
pub fn untwisted_duals_hash() -> [u8; 32] {
    [
        0xc3, 0xc9, 0x7c, 0xf9, 0x68, 0x2b, 0x3e, 0x24, 0x23, 0xa9, 0x74, 0x07, 0x91, 0xe2, 0x88, 0x57, 0xd4, 0x59, 0x25, 0x86, 0xc9, 0xb7, 0x1a, 0x02, 0x20,
        0x53, 0x6e, 0xbe, 0x7c, 0xf7, 0x92, 0x82,
    ]
}

/// [`UNTWISTED_DUALS`] as the leaf a verifier calls: the same rows,
/// carrying the emitted matrix's hash ([`morps_core::sym::Leaf::matrix`]).
pub fn untwisted_duals_leaf() -> LinearMap {
    LinearMap::new(untwisted_dual_rows(), untwisted_duals_hash()).expect("a 128 x 128 map is a matrix")
}

/// `pcs.untwisted_duals` as the leaf the rank-1 species calls, the one
/// constant map the opening uses (`docs/zk-lincheck.md` §7.4).
/// `M[i][u] = (β_u^∨)^{2^{128−i}}`, so `t = M·w` and `κ_i[w] = Sq^i(t_i)`.
/// Built once, from [`untwisted_duals_leaf`].
pub fn untwisted_duals() -> &'static LinearMap {
    static M: OnceLock<LinearMap> = OnceLock::new();
    M.get_or_init(untwisted_duals_leaf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_cart::{AlignedBytes, Artifact};

    // ------------------------------- the terminal weight's maps

    use morps_field::hex::encode as hex;

    /// The pins: setup constants of the field and packing basis have one hash
    /// each, by which a tape names
    /// them and a decider resolves them. If one moves, every recursion statement
    /// that pinned it is stale.
    #[test]
    fn the_maps_hashes_are_pinned() {
        use expect_test::expect;
        // `pcs.untwisted_duals` (`docs/matrix-catalog.md` §4.12).
        expect!["c3c97cf9682b3e2423a9740791e28857d4592586c9b71a0220536ebe7cf79282"].assert_eq(&hex(&untwisted_duals_hash()));
    }

    /// `Matrix::apply` on the parsed CART file is `LinearMap::eval` on the same
    /// inputs, entry for entry: a transposed emission would still give a
    /// plausible vector.
    #[test]
    fn the_maps_are_the_matrices_they_name() {
        use morps_core::sym::Leaf;
        let mut rng = morps_core::testing::SplitMix(0x11A9_0C4E);
        let name = UNTWISTED_DUALS;
        let w = morps_field::PACKING;
        let bytes = AlignedBytes::from_slice(&untwisted_duals_artifact());
        let a = Artifact::parse(&bytes).unwrap();
        let m = a.matrix(a.matrix_by_name(name).expect(name)).unwrap();
        assert_eq!((m.num_rows(), m.num_cols()), (w as u64, w as u64));

        let leaf = untwisted_duals_leaf();
        // The leaf carries the emitted matrix's identity, which
        // is what makes a recorded call resolvable from this file.
        assert_eq!(leaf.matrix(), Some(m.content_hash()), "{name} w={w}");
        assert_eq!(leaf.param(), vec![F128::from_u128(w as u128), F128::from_u128(w as u128)]);

        for trial in 0..4 {
            let x: Vec<F128> = (0..w).map(|_| rng.f128()).collect();
            assert_eq!(m.apply(&x).unwrap(), leaf.eval(&x), "{name} w={w} t{trial}");
        }

        // Entry for entry, against the rows the leaf holds.
        let rows = untwisted_dual_rows();
        for i in [0usize, 1, w / 2, w - 1] {
            for c in [0usize, 5, w - 1] {
                assert_eq!(m.entry(i as u64, c as u64), rows[i][c], "{name} ({i},{c})");
            }
        }
    }
}
