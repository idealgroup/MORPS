//! What each registry id is to the code that reads a tape: its role in the
//! padded extraction (`morps_snark::wiring::padded`) and the shape a decider
//! evaluates a matrix-context call with (`docs/verifier-artifact-format.md`
//! §7).
//!
//! Each crate that owns ids declares its own [`LeafKind`]s in its `leaf`
//! module (`KINDS`: this crate's, `morps_artifact::leaf::KINDS`,
//! `morps_iop::keccak::leaf::KINDS`), and a [`LeafTable`] joins them: the
//! extraction, a level artifact's admission and the decider take the table
//! from their caller, so none of them names an id another crate owns.
//! `morps_snark::recursion::leaf_table` is every crate's kinds.

// Each leaf's `id()` spells its id as a literal: the registry pin
// (`morps-iop/tests/leaf_registry.rs`) scans `id()` bodies for them.

use crate::F128;
use morps_field::eq_table;
/// `core.linear_map`'s id ([`crate::sym::LinearMap`]), for `crate::audit`'s
/// linear pricing and the decider's shape table.
pub const LINEAR_MAP: &str = "core.linear_map";
use crate::sym::Leaf;

/// `level.matrix_mle`'s id (`morps_sumcheck::accumulate::MatrixMleLeaf`).
pub const MATRIX_MLE: &str = "level.matrix_mle";

/// `level.coeff_mle`'s id ([`crate::leaf::CoeffMle`]).
pub const COEFF_MLE: &str = "level.coeff_mle";

/// `level.sent_mle`'s id ([`crate::leaf::SentMle`]).
pub const SENT_MLE: &str = "level.sent_mle";

/// What a leaf is to the extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A deferred evaluation. Its outputs are `Z` cells, and the parent
    /// owes a claim that they are the evaluation at the operands.
    Deferred,
    /// A scalar the parent sends. Its outputs are `P` cells, with the
    /// same claim owed.
    Parent,
    /// `core.linear_map`, written out as linear rows.
    LinearMap,
    /// `level.coeff_mle`, `level.sent_mle` (`docs/zk-pads.md` §11.1): the
    /// extension of the call's leading arguments (a vector of `param[1]`
    /// entries, zero-extended to `2^{param[0]}`) at its trailing `param[0]`
    /// arguments, written out as the point's eq table and a sum of products.
    /// A pure function of its arguments, which are public; a parent's cheaper
    /// reading of a padded child's `p̃` and `x̃` (its own rows and a stream)
    /// is the recursion's, `docs/zk-pads.md` §12.2.
    VectorMle,
}

/// How a matrix-context call wants its matrix evaluated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalShape {
    /// `n → 1`: `M~(x, y)`, both sides bound. The call's `param` is
    /// `[rows, cols]`, its cubes, which must be the file's; or, for a
    /// matrix placed in larger cubes, `[rows, cols, file rows, file
    /// cols, column offset]` ([`crate::claim::Placement`], declared by
    /// `morps_sumcheck::accumulate::MatrixMleLeaf`), which is evaluated exactly.
    /// `param[0]` is where the inputs split.
    Mle,
    /// `n_in → n_out`: `M·x`, the matrix applied to the inputs
    /// themselves rather than to an eq table over them. The call's
    /// `param` is `[n_in, n_out]`, which is the matrix's dimensions
    /// (`docs/verifier-artifact-format.md` §7).
    Linear,
    /// `n → 1`: a **vector** contracted against a weight: `Σ_i w(i)·f(i)`,
    /// the weight a sum over strided boxes of `eq` at the inputs
    /// (`morps_decider::Contraction`, whose layout the call's `param`
    /// carries). What a fixed-bytes claim's deferred vector is read by
    /// (`keccak.fixed_contract`): a claim over a box of instances and a
    /// cut map of cells, which no single point names.
    Contract,
}

/// One registry id and what it is: its extraction role (none for a leaf
/// the extraction refuses) and its matrix shape (none for a leaf whose
/// context is not a matrix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafKind {
    /// The registry id ([`crate::sym::Leaf::id`]).
    pub id: &'static str,
    /// Its role in the padded extraction.
    pub role: Option<Role>,
    /// The shape a decider evaluates its matrix with.
    pub shape: Option<EvalShape>,
}

/// This crate's ids.
pub const KINDS: &[LeafKind] = &[
    LeafKind { id: LINEAR_MAP, role: Some(Role::LinearMap), shape: Some(EvalShape::Linear) },
    LeafKind { id: "level.matrix_mle", role: Some(Role::Deferred), shape: Some(EvalShape::Mle) },
    LeafKind { id: "level.coeff_mle", role: Some(Role::VectorMle), shape: None },
    LeafKind { id: "level.sent_mle", role: Some(Role::VectorMle), shape: None },
];

/// Several crates' [`LeafKind`]s, looked up by id.
#[derive(Clone, Debug)]
pub struct LeafTable {
    kinds: Vec<LeafKind>,
}

impl LeafTable {
    /// The kinds of every set, joined.
    ///
    /// # Panics
    ///
    /// If two kinds share an id.
    pub fn new(sets: &[&[LeafKind]]) -> Self {
        let kinds: Vec<LeafKind> = sets.iter().flat_map(|s| s.iter().copied()).collect();
        for (i, k) in kinds.iter().enumerate() {
            assert!(kinds[..i].iter().all(|j| j.id != k.id), "leaf table: {} is declared twice", k.id);
        }
        Self { kinds }
    }

    /// The kind of the leaf named `id`.
    pub fn get(&self, id: &str) -> Option<&LeafKind> {
        self.kinds.iter().find(|k| k.id == id)
    }

    /// The role of the leaf named `id`. An id with no role here is an
    /// error, never a guess.
    ///
    /// # Errors
    ///
    /// For an id the table does not know or gives no role.
    pub fn role(&self, id: &str) -> Result<Role, String> {
        self.get(id).and_then(|k| k.role).ok_or_else(|| format!("padded wiring: leaf {id} has no role here"))
    }

    /// The shape the leaf named `id` implies, or `None` for an id whose
    /// context is not a matrix.
    pub fn shape(&self, id: &str) -> Option<EvalShape> {
        self.get(id).and_then(|k| k.shape)
    }
}

/// `level.coeff_mle`: `p̃` at a point of `l_p` coordinates
/// (`docs/zk-pads.md` §11.1), the extension of the primitive vector `p`
/// zero-extended to `2^{l_p}`. A pure function of its inputs: the call's
/// arguments are `p` itself (`len` entries, the `p` program's nodes on a
/// compiled tape, so the program is recorded as tape nodes and every reader
/// of the tape computes the same `p`) and then the point. `param = [l_p,
/// len]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoeffMle {
    /// `log₂` of `p`'s box.
    pub l_p: usize,
    /// `p`'s entries.
    pub len: usize,
}

impl Leaf for CoeffMle {
    fn id(&self) -> &'static str {
        "level.coeff_mle"
    }
    fn param(&self) -> Vec<F128> {
        vec![F128::from_u128(self.l_p as u128), F128::from_u128(self.len as u128)]
    }
    fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        vec![vector_mle(inputs, self.len, self.l_p, "level.coeff_mle")]
    }
}

/// `level.sent_mle`: `x̃` at a point of `l_x` coordinates
/// (`docs/zk-pads.md` §5.4), over the IOP's padded elements as sent, in
/// transcript order. Pure, as [`CoeffMle`]: the arguments are the `len`
/// elements (their `Msg` atoms on a tape), then the point. `param = [l_x,
/// len]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SentMle {
    /// `log₂` of `x`'s box.
    pub l_x: usize,
    /// `x`'s entries.
    pub len: usize,
}

impl Leaf for SentMle {
    fn id(&self) -> &'static str {
        "level.sent_mle"
    }
    fn param(&self) -> Vec<F128> {
        vec![F128::from_u128(self.l_x as u128), F128::from_u128(self.len as u128)]
    }
    fn eval(&self, inputs: &[F128]) -> Vec<F128> {
        vec![vector_mle(inputs, self.len, self.l_x, "level.sent_mle")]
    }
}

/// The extension of `inputs[..len]`, zero-extended to `2^l`, at the `l`
/// coordinates after it.
fn vector_mle(inputs: &[F128], len: usize, l: usize, id: &str) -> F128 {
    assert_eq!(inputs.len(), len + l, "{id}: the vector, then one coordinate a bit of its box");
    assert!(len <= 1 << l, "{id}: the vector overflows its box");
    let (v, point) = inputs.split_at(len);
    morps_field::dot(&eq_table(point)[..len], v)
}
