//! **How a compiled level tape's calls are answered** (`docs/zk-pads.md`
//! §5.6, `docs/recursion.md` §2.5): by its files or its leaves built from
//! their params ([`Answers`]), the tape run over its proof so answered
//! ([`run`], the decider's and a parent's one run of a child).

use morps_core::sym::Leaf;
use morps_core::trace::Tape;
use morps_field::F128;

/// **How a call of a compiled level tape is answered** ([`calls`]).
pub enum Call {
    /// A call that names its matrix: answered from that matrix.
    File,
    /// A `level.coeff_mle` leaf, built from its params.
    Coeff(morps_core::leaf::CoeffMle),
    /// A `level.sent_mle` leaf, built from its params.
    Sent(morps_core::leaf::SentMle),
    /// Any other call: the opening's row half's, or the caller's.
    Other,
}

impl Call {
    /// The leaf a vector MLE's call is built as; `None` for any other call.
    pub fn pure(&self) -> Option<&dyn Leaf> {
        match self {
            Call::Coeff(l) => Some(l),
            Call::Sent(l) => Some(l),
            Call::File | Call::Other => None,
        }
    }
}

/// **A compiled level tape's calls, each by how it is answered**: a vector
/// MLE's leaf built from its params `[l, n]`, which must fit its arguments
/// (`n + l` of them, `2^l` the least box that holds `n`).
///
/// # Errors
///
/// A vector MLE whose params are not `[l, n]` or do not fit its arguments.
pub fn calls(tape: &Tape) -> Result<Vec<Call>, String> {
    use morps_core::leaf::{COEFF_MLE, SENT_MLE};
    let usize_of = |p: &F128| usize::try_from(p.to_u128()).map_err(|_| "a param out of range".to_string());
    let mut out = Vec::with_capacity(tape.calls.len());
    for (i, call) in tape.calls.iter().enumerate() {
        out.push(match (call.id.as_str(), call.matrix) {
            (_, Some(_)) => Call::File,
            (COEFF_MLE | SENT_MLE, None) => {
                let [l, n] = call.param.as_slice() else { return Err(format!("call {i} ({}): param [l, n]", call.id)) };
                let (l, len) = (usize_of(l)?, usize_of(n)?);
                if len.checked_add(l) != Some(call.inputs.len()) || l != morps_core::mle::log2_ceil(len) {
                    return Err(format!("call {i} ({}): {} arguments for a vector of {len} in a box of 2^{l}", call.id, call.inputs.len()));
                }
                if call.id == COEFF_MLE {
                    Call::Coeff(morps_core::leaf::CoeffMle { l_p: l, len })
                } else {
                    Call::Sent(morps_core::leaf::SentMle { l_x: l, len })
                }
            }
            _ => Call::Other,
        });
    }
    Ok(out)
}

/// **A compiled level tape's calls with the leaves its proof answers**:
/// [`calls`], and the opening's row half's leaves from the stream's
/// `ū` ([`crate::leaf::RowLeaves`]). A call that names its matrix is the
/// caller's to answer.
pub struct Answers {
    row: crate::leaf::RowLeaves,
    calls: Vec<Call>,
}

impl Answers {
    /// The answers of `tape`'s calls over the proof stream `stream`.
    ///
    /// # Errors
    ///
    /// A stream with no `ū`, a row half or a vector MLE whose params refuse.
    pub fn of(tape: &Tape, stream: &[u8]) -> Result<Self, String> {
        let u_bar = crate::artifact::u_bar_of(tape, stream).ok_or("the proof's stream holds no ū")?;
        Ok(Self { row: crate::leaf::RowLeaves::of(tape, &u_bar)?, calls: calls(tape)? })
    }

    /// Each call, by how it is answered.
    pub fn calls(&self) -> &[Call] {
        &self.calls
    }

    /// The leaf of call `i`, of id `id`: one built from its params, or the
    /// row half's by its id (`core.linear_map`, which names its matrix,
    /// among them); `None` for an id the row half does not call.
    pub fn leaf(&self, i: usize, id: &str) -> Option<&dyn Leaf> {
        self.calls[i].pure().or_else(|| self.row.leaf(id))
    }
}

/// **The code `art`'s opening encodes with** (`pcs.encode` at its dims),
/// which [`run`]'s query set reads.
///
/// # Errors
///
/// The opening's numbers refuse a code.
pub fn code(art: &crate::artifact::Content) -> Result<morps_core::code::OpeningCode, String> {
    morps_core::code::OpeningCode::new(art.dims.log_domain, morps_core::mle::log2_ceil(art.dims.row))
}

/// **A compiled level tape run over its proof** in the padded meaning
/// (`morps_core::interp::run_proof`, `docs/zk-pads.md` §7.2): `leaves` one a
/// call, in call order; the query set over `file`'s trailer at `art`'s
/// [`code`], its hashes into `hashes`; the inputs the
/// public item `sponge` absorbed, its permutations told to its sink. Returns the run, its atoms and the hashes;
/// `sponge` is left where the tape leaves it. Nothing is decided.
///
/// # Errors
///
/// The run refuses.
pub fn run<H: morps_core::query::HashSink, O: morps_hash::PermSink>(
    art: &crate::artifact::Content,
    code: &morps_core::code::OpeningCode,
    leaves: &[&dyn Leaf],
    file: &crate::file::ProofFile,
    sponge: &mut morps_core::transcript::Transcript<O>,
    hashes: H,
) -> Result<(morps_core::interp::ProofWalk, morps_core::interp::Atoms<F128>, H), morps_core::VerifyError> {
    let (vals, atoms, hashes) = values(art, code, leaves, file, sponge, hashes)?;
    Ok((morps_core::interp::walk_of(&art.tape, &vals, &atoms), atoms, hashes))
}

/// [`run`]'s node values in place of its run (`morps_core::interp::run_values`):
/// what a parent gathers its child's cells from.
///
/// # Errors
///
/// As [`run`].
pub fn values<H: morps_core::query::HashSink, O: morps_hash::PermSink>(
    art: &crate::artifact::Content,
    code: &morps_core::code::OpeningCode,
    leaves: &[&dyn Leaf],
    file: &crate::file::ProofFile,
    sponge: &mut morps_core::transcript::Transcript<O>,
    hashes: H,
) -> Result<(Vec<F128>, morps_core::interp::Atoms<F128>, H), morps_core::VerifyError> {
    use morps_core::interp;
    let tape = &art.tape;
    let inputs = interp::public_inputs(tape.inputs, sponge)?;
    let inst = interp::Instance { leaves, inputs: &inputs };
    let fixed: [&dyn morps_core::query::Code; 1] = [code];
    let mut queries = interp::Queries { advice: file.opened.advice(), fixed: &fixed, hashes };
    let replay = morps_core::wire::ProofReader::new(&file.stream);
    let (vals, atoms) = interp::run_values(tape, &inst, &mut queries, sponge, replay)?;
    Ok((vals, atoms, queries.hashes))
}
