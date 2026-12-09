//! **Matrix claims, in any value ring.** A point on a matrix's `(rows,
//! cols)` cube ([`MatPoint`]), a claim's column weight ([`ColWeight`]) and
//! its further column terms ([`ColTerm`]) — the parts the fold engine
//! (`morps_sumcheck::fold`) consumes on both sides, the prover's in `F128` and the
//! verifier's in its domain. And the accumulator's data: a level's
//! configuration ([`ProofConfig`]), the claims it hands on ([`Accumulator`],
//! [`OwedClaim`]), the objects they read ([`DeferredCall`]) and where a matrix
//! sits ([`Placement`]).

use crate::F128;
use crate::mle::eq_at;
use crate::sym::{Arith, Claim, Leaf};

/// A point on a matrix's `(rows, cols)` cube, stored once in the fold's
/// joint order `cols ‖ rows`, each half LSB-first: the z-vector order
/// (`morps_sumcheck::fold::z_vector`, `morps_sumcheck::fold::ZNumbering`) and the order
/// the fold binds (round `i` reads coordinate `ν − 1 − i`). The halves and
/// the leaf-input order `rows ‖ cols` are views.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatPoint<V> {
    joint: Vec<V>,
    nu_cols: usize,
}

impl<V> MatPoint<V> {
    /// A point from its joint coordinates `cols ‖ rows`, the first
    /// `nu_cols` the columns.
    pub fn from_betas(betas: Vec<V>, nu_cols: usize) -> Self {
        assert!(nu_cols <= betas.len(), "a point has at most its width in column coordinates");
        Self { joint: betas, nu_cols }
    }

    /// The row half, `rows[k]` ↔ row bit `k`.
    pub fn rows(&self) -> &[V] {
        &self.joint[self.nu_cols..]
    }

    /// The column half, `cols[k]` ↔ column bit `k`.
    pub fn cols(&self) -> &[V] {
        &self.joint[..self.nu_cols]
    }

    /// The row half, to change in place.
    #[cfg(any(test, feature = "testing"))]
    pub fn rows_mut(&mut self) -> &mut [V] {
        &mut self.joint[self.nu_cols..]
    }

    /// The column half, to change in place.
    #[cfg(any(test, feature = "testing"))]
    pub fn cols_mut(&mut self) -> &mut [V] {
        &mut self.joint[..self.nu_cols]
    }

    /// The joint coordinates, `cols ‖ rows`: round `i` of a fold over the
    /// whole point binds coordinate `ν − 1 − i`.
    pub fn betas(&self) -> &[V] {
        &self.joint
    }

    /// Its `(row, column)` coordinate counts.
    pub fn dims(&self) -> (usize, usize) {
        (self.joint.len() - self.nu_cols, self.nu_cols)
    }
}

impl<V: Clone> MatPoint<V> {
    /// A point from its two halves.
    pub fn new(rows: &[V], cols: &[V]) -> Self {
        Self { joint: cols.iter().chain(rows).cloned().collect(), nu_cols: cols.len() }
    }

    /// A point from a leaf's inputs `rows ‖ cols`, the first `nu_rows`
    /// the rows.
    pub fn from_inputs(inputs: &[V], nu_rows: usize) -> Self {
        let (rows, cols) = inputs.split_at(nu_rows);
        Self::new(rows, cols)
    }

    /// The row half in a host's binding order
    /// ([`coords_in_host_order`]).
    pub fn rows_in(&self, order: &[usize]) -> Vec<V> {
        coords_in_host_order(self.rows(), order)
    }
}

impl<V: Arith> MatPoint<V> {
    /// Both halves zero-extended on the high side to `dims` — the
    /// low-corner lift's point map ([`lift_point`]).
    pub fn lifted(&self, dims: (usize, usize)) -> Self {
        Self::new(&lift_point(self.rows(), dims.0), &lift_point(self.cols(), dims.1))
    }
}

/// A table over a block of column bits, as a claim's column weight holds
/// it: the block and its nonzero entries (the closing check pays one
/// multiplication per entry; the prover densifies it once, [`Self::dense`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseTable<V> {
    /// The block's lowest column bit.
    pub lo_bit: usize,
    /// The block's width in bits.
    pub log_len: usize,
    /// `(block value, entry)`, any order, no duplicates.
    pub entries: Vec<(usize, V)>,
}

impl<V> SparseTable<V> {
    /// A dense table, keeping the entries that are not `zero`.
    #[cfg(any(test, feature = "testing"))]
    pub fn from_dense(lo_bit: usize, table: Vec<V>, is_zero: impl Fn(&V) -> bool) -> Self {
        assert!(table.len().is_power_of_two() && !table.is_empty(), "fold: a table has a power-of-two length");
        let log_len = table.len().trailing_zeros() as usize;
        let entries = table.into_iter().enumerate().filter(|(_, e)| !is_zero(e)).collect();
        SparseTable { lo_bit, log_len, entries }
    }
}

impl<V: Arith> SparseTable<V> {
    /// Every entry of the block, `out[i]` at block bits `= i`, zero where
    /// none is held.
    pub fn dense(&self) -> Vec<V> {
        let mut out = vec![V::zero(); 1usize << self.log_len];
        for (i, e) in &self.entries {
            out[*i] = e.clone();
        }
        out
    }
}

/// A claim's column weight: `Tensor` is `eq(cols, ·)`; `Table` replaces the
/// eq factor on one block of column bits by the table (the point's
/// coordinates inside the block are ignored; keep them zero, one canonical
/// form). A committed claim is a tensor: the eq-stripped stream that binds
/// a committed point has no place for a table. The clear batch runs in
/// sum-rule form with an explicit folded weight, so any vector works there
/// (a folded chain's layers' column weights are a χ bracket over the three
/// `x`-bits, `docs/keccak-gkr.tex` §7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColWeight<V> {
    /// `eq(cols, ·)` over every column bit.
    Tensor,
    /// `eq(cols, ·)` outside the table's block, the table inside it.
    Table(SparseTable<V>),
}

impl<V> ColWeight<V> {
    /// The table, when there is one.
    pub fn table(&self) -> Option<&SparseTable<V>> {
        match self {
            ColWeight::Tensor => None,
            ColWeight::Table(t) => Some(t),
        }
    }
}

/// Where a column term's tensor factor sits. A term's weight is a tensor
/// over the coordinates outside its table's block: an explicit point pays
/// one multiplication per coordinate; at the origin the tensor is
/// `Π (1 + ρ_l)`, one value for every such term against one landing point,
/// which the closing check evaluates once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TermPoint<V> {
    /// An explicit column point: the tensor is `eq(point, ·)` outside
    /// the block.
    At(Vec<V>),
    /// The origin, as above.
    Origin,
}

impl<V> TermPoint<V> {
    /// The point's coordinates, or `None` at the origin.
    pub fn coords(&self) -> Option<&[V]> {
        match self {
            TermPoint::At(p) => Some(p),
            TermPoint::Origin => None,
        }
    }
}

/// One more column term on a claim: `scale · w`, `w` the term's weight at
/// `point`, added to the claim's own column weight. One claim carries two
/// linear functionals of the same row this way (a χ layer's terminal
/// bracket and its round-constant offset κ, `docs/keccak-gkr.tex` §7),
/// whose separate values the verifier never learns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColTerm<V = F128> {
    /// The term's coefficient.
    pub scale: V,
    /// Where the term's tensor factor sits.
    pub point: TermPoint<V>,
    /// The term's weight over the block, as for a claim's.
    pub weight: ColWeight<V>,
}

/// One evaluation claim on a matrix, in a value ring: the prover's in
/// `F128`, a native verifier's as constants, a recording one's over
/// committed cells. It states
///
/// ```text
/// value = Σ_{r,c} eq(rows, r)·[w(c) + Σ_t scale_t·w_t(c)]·M[r][c]
/// ```
///
/// with `w` the column weight at the point's columns ([`ColWeight`]) and
/// `w_t` the further terms ([`ColTerm`]). A tensor claim has neither table
/// nor term, and every committed claim is one. A claim does not name its
/// matrix: a fold routes its claims by its statement
/// (`morps_sumcheck::fold::FoldStatement::matrix_of`), an accumulator holds one
/// claim per matrix in configuration order, and a level statement pairs
/// each output claim with its [`MatrixId`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a deferred matrix claim: fold it or hand it on"]
pub struct MatClaim<V = F128> {
    /// The point.
    pub at: MatPoint<V>,
    /// The claimed value.
    pub value: V,
    /// The column weight.
    pub weight: ColWeight<V>,
    /// Further column terms, **added** to the weight. Empty for a tensor
    /// claim and for every committed claim.
    pub extra: Vec<ColTerm<V>>,
}

impl<V> MatClaim<V> {
    /// **A pure tensor claim**: `value` at `at`.
    pub fn tensor(at: MatPoint<V>, value: V) -> Self {
        Self { at, value, weight: ColWeight::Tensor, extra: Vec::new() }
    }

    /// The claim with one more column term.
    pub fn with_term(mut self, t: ColTerm<V>) -> Self {
        self.extra.push(t);
        self
    }

    /// Whether its column weight is the tensor alone (the only kind a
    /// committed claim may be).
    pub fn is_tensor(&self) -> bool {
        matches!(self.weight, ColWeight::Tensor) && self.extra.is_empty()
    }
}

impl<V: Clone> MatClaim<V> {
    /// A point claim in leaf-input order `rows ‖ cols`, the first
    /// `nu_rows` coordinates the rows, as a tensor claim.
    pub fn of_claim(c: &Claim<V>, nu_rows: usize) -> Self {
        Self::tensor(MatPoint::from_inputs(&c.point, nu_rows), c.eval.clone())
    }
}

impl<V: Arith> MatClaim<V> {
    /// The claim with its column weight's block read from `t`; the
    /// point's coordinates inside the block are zero.
    pub fn with_table(mut self, t: SparseTable<V>) -> Self {
        self.weight = ColWeight::Table(t);
        self
    }
}

/// A matrix in a level's configuration numbering: an index into
/// `ProofConfig`'s matrices (an accumulator's order, and how a level
/// statement names the matrices it hosts and folds).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MatrixId(pub usize);

// ------------------------------------------------------------ MapVal

/// The same structure over another value ring: every value mapped by one
/// function, every index and shape copied. Lifting public data into a
/// domain is `map(|x| dom.lift(*x))`; reading a verifier's outputs back as
/// field elements is `try_map` with a fallible `public`.
pub trait MapVal {
    /// The values it holds.
    type V;
    /// It, holding `W`s.
    type Out<W>;
    /// Every value through `f`, in field order, the first error returned.
    fn try_map<W, E>(&self, f: &mut impl FnMut(&Self::V) -> Result<W, E>) -> Result<Self::Out<W>, E>;
    /// Every value through `f`.
    fn map<W>(&self, mut f: impl FnMut(&Self::V) -> W) -> Self::Out<W> {
        match self.try_map(&mut |v| Ok::<W, std::convert::Infallible>(f(v))) {
            Ok(x) => x,
            Err(e) => match e {},
        }
    }

    /// A verifier's fixed values read out ([`crate::sym::Fixed::get`]):
    /// free, and one way.
    fn read_out<W: Clone>(&self) -> Self::Out<W>
    where
        Self: MapVal<V = crate::sym::Fixed<W>>,
    {
        self.map(|v| v.get().clone())
    }

    /// Every value taken as fixed with nothing fixing it
    /// ([`crate::sym::assume_fixed`]): test-only, for a fragment run on
    /// values its test hands in.
    #[cfg(any(test, feature = "testing"))]
    fn assume_fixed(&self) -> Self::Out<crate::sym::Fixed<Self::V>>
    where
        Self::V: Clone,
    {
        self.map(|v| crate::sym::assume_fixed(v.clone()))
    }
}

/// [`MapVal`](crate::claim::MapVal) for a struct `Name<V>`: its fields
/// mapped in the order listed (the order `try_map` visits), each by its
/// kind: `val` a `V`, `vec` a `Vec<V>`, `vecs` a `Vec<Vec<V>>`, `nested` a
/// `MapVal` (or a `Vec` of them), `opt` an `Option` of one, and `copy` /
/// `clone` a field holding no value.
#[macro_export]
macro_rules! map_val {
    (@val $f:ident, $x:expr) => { $f(&$x)? };
    (@vec $f:ident, $x:expr) => { $x.iter().map(&mut *$f).collect::<Result<_, _>>()? };
    (@vecs $f:ident, $x:expr) => { $x.iter().map(|p| p.iter().map(&mut *$f).collect()).collect::<Result<_, _>>()? };
    (@nested $f:ident, $x:expr) => { $x.try_map($f)? };
    (@opt $f:ident, $x:expr) => { $x.as_ref().map(|c| c.try_map($f)).transpose()? };
    (@copy $f:ident, $x:expr) => { $x };
    (@clone $f:ident, $x:expr) => { $x.clone() };
    ($ty:ident { $($kind:ident $field:ident),* $(,)? }) => {
        impl<V> $crate::claim::MapVal for $ty<V> {
            type V = V;
            type Out<W> = $ty<W>;
            fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<$ty<W>, E> {
                #[allow(unused_imports, reason = "unused when no field maps through the trait")]
                use $crate::claim::MapVal as _;
                Ok($ty { $($field: $crate::map_val!(@$kind f, self.$field)),* })
            }
        }
    };
}

/// A fixed value is its own one value: a verifier's bare point (`[Fixed<F128>]`)
/// reads out like a claim does.
impl<V> MapVal for crate::sym::Fixed<V> {
    type V = crate::sym::Fixed<V>;
    type Out<W> = W;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&Self::V) -> Result<W, E>) -> Result<W, E> {
        f(self)
    }
}

/// A field element is its own one value: [`MapVal`] over a bare point or a
/// table (`[F128]`).
impl MapVal for F128 {
    type V = F128;
    type Out<W> = W;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&F128) -> Result<W, E>) -> Result<W, E> {
        f(self)
    }
}

impl<T: MapVal> MapVal for [T] {
    type V = T::V;
    type Out<W> = Vec<T::Out<W>>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&T::V) -> Result<W, E>) -> Result<Vec<T::Out<W>>, E> {
        self.iter().map(|x| x.try_map(f)).collect()
    }
}

crate::map_val!(MatPoint { vec joint, copy nu_cols });

impl<V> MapVal for SparseTable<V> {
    type V = V;
    type Out<W> = SparseTable<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<SparseTable<W>, E> {
        let entries = self.entries.iter().map(|(i, e)| Ok((*i, f(e)?))).collect::<Result<_, E>>()?;
        Ok(SparseTable { lo_bit: self.lo_bit, log_len: self.log_len, entries })
    }
}

impl<V> MapVal for ColWeight<V> {
    type V = V;
    type Out<W> = ColWeight<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<ColWeight<W>, E> {
        Ok(match self {
            ColWeight::Tensor => ColWeight::Tensor,
            ColWeight::Table(t) => ColWeight::Table(t.try_map(f)?),
        })
    }
}

impl<V> MapVal for TermPoint<V> {
    type V = V;
    type Out<W> = TermPoint<W>;
    fn try_map<W, E>(&self, f: &mut impl FnMut(&V) -> Result<W, E>) -> Result<TermPoint<W>, E> {
        Ok(match self {
            TermPoint::At(p) => TermPoint::At(p.iter().map(&mut *f).collect::<Result<_, E>>()?),
            TermPoint::Origin => TermPoint::Origin,
        })
    }
}

crate::map_val!(ColTerm { val scale, nested point, nested weight });

crate::map_val!(Claim { vec point, val eval });

crate::map_val!(MatClaim { nested at, val value, nested weight, nested extra });

impl<T: MapVal> MapVal for (MatrixId, T) {
    type V = T::V;
    type Out<W> = (MatrixId, T::Out<W>);
    fn try_map<W, E>(&self, f: &mut impl FnMut(&T::V) -> Result<W, E>) -> Result<(MatrixId, T::Out<W>), E> {
        Ok((self.0, self.1.try_map(f)?))
    }
}

/// How a matrix a level holds sits over the matrix its digest names
/// (`morps_sumcheck::fold::FoldMatrixProver::placement`): at its own cubes, or placed in larger
/// ones (rows in the low corner, columns at an aligned block,
/// `morps_sumcheck::matrix::OffsetLifted`). A deferred evaluation declares it
/// (`morps_sumcheck::accumulate::MatrixMleLeaf`'s param), so the decider evaluates
/// exactly the declared object and refuses any size mismatch it does not
/// account for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// The file's matrix, at its own cubes.
    Own,
    /// A matrix of `inner` cubes `(rows, cols)`, rows in the low corner,
    /// columns from `col_offset`, a multiple of its own column count.
    Lifted {
        /// The placed matrix's own cubes: the file's.
        inner: (usize, usize),
        /// First column of its block.
        col_offset: usize,
    },
}

impl Placement {
    /// A matrix at `dims` placed as `self`, placed again at `col_offset`
    /// inside `outer`: the offsets add. A placement that moves nothing is
    /// [`Placement::Own`], so every object has one spelling.
    pub fn within(self, dims: (usize, usize), col_offset: usize, outer: (usize, usize)) -> Self {
        let (inner, below) = match self {
            Placement::Own => (dims, 0),
            Placement::Lifted { inner, col_offset } => (inner, col_offset),
        };
        match (inner == outer, col_offset + below) {
            (true, 0) => Placement::Own,
            (_, col_offset) => Placement::Lifted { inner, col_offset },
        }
    }

    /// The placed matrix's extension from the file's: `mle` at the low
    /// coordinates, times `eq(x_high, 0)` on the rows and `eq(y_high, block)`
    /// on the columns. The points are at the placed cubes.
    pub fn mle<E>(self, x: &[F128], y: &[F128], mle: impl FnOnce(&[F128], &[F128]) -> Result<F128, E>) -> Result<F128, E> {
        match self {
            Placement::Own => mle(x, y),
            Placement::Lifted { inner: (ir, ic), col_offset } => {
                let ((xl, xh), (yl, yh)) = (x.split_at(ir), y.split_at(ic));
                Ok(mle(xl, yl)? * eq_at(xh, 0) * eq_at(yh, (col_offset >> ic) as u64))
            }
        }
    }

    /// A `level.matrix_mle` call's param (`morps_sumcheck::accumulate::MatrixMleLeaf`): `[ν_rows,
    /// ν_cols]` at the file's own cubes, `[ν_rows, ν_cols, file rows, file
    /// cols, column offset]` for the file placed in `dims`.
    pub fn to_param(&self, dims: (usize, usize)) -> Vec<F128> {
        let p = match *self {
            Placement::Own => vec![dims.0, dims.1],
            Placement::Lifted { inner: (r, c), col_offset } => vec![dims.0, dims.1, r, c, col_offset],
        };
        p.into_iter().map(|d| F128::from_u128(d as u128)).collect()
    }

    /// The dims and placement a `level.matrix_mle` param declares
    /// ([`Self::to_param`]). Whether the declaration fits the file is the
    /// decider's to check.
    pub fn from_param(param: &[F128]) -> Result<((usize, usize), Self), String> {
        let p: Vec<usize> = param.iter().map(|p| usize::try_from(p.to_u128()).ok()).collect::<Option<_>>().ok_or("a param entry is out of range")?;
        match *p.as_slice() {
            [rows, cols] => Ok(((rows, cols), Placement::Own)),
            [rows, cols, ir, ic, col_offset] => Ok(((rows, cols), Placement::Lifted { inner: (ir, ic), col_offset })),
            _ => Err(format!(
                "an Mle-shaped leaf's param is [rows, cols] or [rows, cols, file rows, file cols, column offset], \
                 this one has {} entries",
                param.len()
            )),
        }
    }
}

/// Zero-extend a point on the high side to `nu` coordinates (`pt ‖
/// 0…0`) — the low-corner lift's point map, in any domain.
pub fn lift_point<V: Arith>(pt: &[V], nu: usize) -> Vec<V> {
    assert!(pt.len() <= nu, "a lift adds coordinates");
    let mut out = pt.to_vec();
    out.resize(nu, V::zero());
    out
}

/// A point's coordinates in a host's binding order: `morps_sumcheck::fold::in_host_order`'s
/// variables, LSB-first (round `i`'s coordinate at `n − 1 − i`).
pub fn coords_in_host_order<T: Clone>(coords: &[T], order: &[usize]) -> Vec<T> {
    let n = order.len();
    (0..n).map(|b| coords[order[n - 1 - b]].clone()).collect()
}

/// An accumulator: one claim per matrix, in configuration order, each at
/// its matrix's claim dims (the cubes the level's host for that matrix
/// walks, derived by both sides, `morps_snark::CompiledShape::claim_dims`): a hosted
/// matrix's own rows and the witness cube, a statement-folded matrix's own
/// cubes, the fold's master dims for a matrix the fold keeps (lifted
/// matrices carry lifted claims, the lift [`ProofConfig::dims`]'s low
/// corner). No point carries a padding coordinate
/// (`docs/matrix-folding.md` §13.4). Every matrix is deferred: its claims
/// are checked by the parent and finally by the decider.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[must_use = "the level's deferred matrix claims: hand them on"]
pub struct Accumulator {
    /// One claim per matrix, in configuration order.
    pub claims: Vec<MatClaim>,
    /// What the level took over from the child it verified: one claim per
    /// object the child's deferred evaluations read, in the child's first-call
    /// order, each folded to this level's point
    /// (`docs/recursion.md` §4). Each names its object
    /// ([`OwedClaim::call`]), so the decider needs nothing of the configuration.
    /// Empty for a level that verifies no child.
    pub owed: Vec<OwedClaim>,
}

/// What a deferred evaluation reads: the leaf's registry id, its param and
/// the CART content hash its call declares
/// (`docs/recursion.md` §4.1). Two calls with the same three
/// read the same multilinear function, so their claims merge; the decider
/// evaluates any of them from the file the digest names, with the shape the
/// id selects ([`crate::leaf::EvalShape`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeferredCall {
    /// The leaf's registry id ([`Leaf::id`]).
    pub id: String,
    /// The call's param ([`Leaf::param`]): the dims a matrix is read at,
    /// a contraction's accessors.
    pub param: Vec<F128>,
    /// The matrix or vector it reads, by CART content hash
    /// ([`Leaf::matrix`]).
    pub digest: [u8; 32],
}

impl DeferredCall {
    /// The object `leaf` evaluates: its id, param and matrix.
    ///
    /// # Errors
    ///
    /// If the leaf declares no matrix (no deferred evaluation).
    pub fn of(leaf: &dyn Leaf) -> Result<Self, String> {
        let digest = leaf.matrix().ok_or_else(|| format!("{}: a leaf that declares no matrix is not deferred", leaf.id()))?;
        Ok(Self { id: leaf.id().to_string(), param: leaf.param(), digest })
    }

    /// The call a level's own claim on a matrix is: its extension at cubes
    /// `dims`, the file's own (`morps_sumcheck::accumulate::MatrixMleLeaf` over a matrix at its own
    /// cubes).
    pub fn matrix_mle(dims: (usize, usize), digest: [u8; 32]) -> Self {
        Self { id: crate::leaf::MATRIX_MLE.into(), param: Placement::Own.to_param(dims), digest }
    }

    /// The cubes the call reads its matrix at ([`matrix_dims`]).
    pub fn matrix_dims(&self) -> Option<(usize, usize)> {
        matrix_dims(&self.id, &self.param)
    }
}

/// The cubes a matrix call reads its matrix at, `(rows, cols)`: a
/// `level.matrix_mle` call's dims ([`Placement::from_param`], inputs
/// rows then columns). Any other call, or a param that does not decode,
/// reads no matrix at cubes.
pub fn matrix_dims(id: &str, param: &[F128]) -> Option<(usize, usize)> {
    match id {
        crate::leaf::MATRIX_MLE => Placement::from_param(param).ok().map(|(dims, _)| dims),
        _ => None,
    }
}

/// A claim a level owes for the child it verified, folded to the level's
/// own point: the object [`Self::call`] reads is `value` at `point`, the
/// call's inputs in order (`docs/recursion.md` §4.4).
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "an owed claim: the level must hand it on"]
pub struct OwedClaim<V = F128> {
    /// The object.
    pub call: DeferredCall,
    /// Where it is claimed: the leaf's inputs.
    pub point: Vec<V>,
    /// The claimed value.
    pub value: V,
}

crate::map_val!(OwedClaim { clone call, vec point, val value });

/// Where a level carries one matrix, as its configuration declares it
/// (`docs/recursion.md` §3.7): the dims it is handed at, what
/// its lincheck may read, and the cubes a decider evaluates its claim at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placed {
    /// Lifted into the level's master dims at the low corner: every matrix a
    /// claim row, the lincheck or the level fold reads.
    Master,
    /// At its own cubes `(rows, cols)`, which need not fit the level's: a
    /// matrix the level statement accumulates entirely
    /// (`morps_snark::StatementHost::folded`), read by no claim row,
    /// lincheck or level fold (the SC consumer's `W`, whose columns are the
    /// child's `P̂` index).
    Own(usize, usize),
}

/// The level's fixed public configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofConfig {
    /// The CART content hash of each matrix. Every matrix is deferred.
    pub digests: Vec<[u8; 32]>,
    /// Master fold dims (`dims.1` the witness cube). Every [`Placed::Master`]
    /// matrix is lifted to these at the low corner, the placement a decider
    /// evaluates (`morps_decider::Decider::decide_claims`); a level refuses a
    /// deferred matrix placed anywhere else ([`Placement`],
    /// `morps_snark`'s hosting).
    pub dims: (usize, usize),
    /// Where each matrix is carried ([`Placed`]), one per digest.
    pub placed: Vec<Placed>,
    /// The committed children: how many accumulators the level takes through
    /// its `z` region, one claim a matrix each ([`Self::check_child`]). Two for
    /// a level that accumulates children it does not verify; none for one whose
    /// child reaches it through the SC consumer, whose claims the statement
    /// commits (`docs/recursion.md` §3.7).
    pub children: usize,
}

impl ProofConfig {
    /// A configuration whose every matrix is carried at the level's dims
    /// ([`Placed::Master`]), with two children.
    pub fn at_master_dims(digests: Vec<[u8; 32]>, dims: (usize, usize)) -> Self {
        let placed = vec![Placed::Master; digests.len()];
        Self { digests, dims, placed, children: 2 }
    }

    /// Matrices, one per digest — the accumulator's width.
    pub fn n_matrices(&self) -> usize {
        self.digests.len()
    }

    /// The dims matrix `d` is handed at ([`Placed`]).
    pub fn matrix_dims(&self, d: usize) -> (usize, usize) {
        match self.placed[d] {
            Placed::Master => self.dims,
            Placed::Own(r, c) => (r, c),
        }
    }

    /// The matrices the lincheck reads, by config index: those carried at the
    /// level's dims.
    pub fn lin_matrices(&self) -> Vec<usize> {
        (0..self.n_matrices()).filter(|&d| self.placed[d] == Placed::Master).collect()
    }
    /// F-rule assert: a child is one claim per matrix, in configuration order,
    /// each at its matrix's claim dims (`dims`), with no owed claims.
    pub fn check_child(&self, acc: &Accumulator, dims: &[(usize, usize)]) {
        assert_eq!(acc.claims.len(), self.n_matrices(), "one claim per matrix");
        assert_eq!(dims.len(), self.n_matrices(), "claim dims for every matrix");
        for (d, cl) in acc.claims.iter().enumerate() {
            assert_eq!((cl.at.rows().len(), cl.at.cols().len()), dims[d], "claim {d} at its matrix's claim dims");
        }
        // A child's owed claims reach a level through the SC consumer that
        // verified it; a committed child's would be dropped undecided.
        assert!(acc.owed.is_empty(), "a committed child carries no owed claims");
    }
}
