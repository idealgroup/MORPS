//! The claims a verified child owes, folded by its parent
//! (`docs/recursion.md` §4): the SC consumer's one committed-point claim
//! per `Z` cell of the child's system ([`super::consumer::ScMade`]'s
//! `owed`), taken by the level.
//!
//! Each claim either joins the host of the level's own claim on the same
//! object, one [`Route`] per such object (§4.3), or folds in a cube of its
//! own: the claims grouped by object, the objects by cube, each cube one
//! fold ([`morps_sumcheck::fold`]) of committed streams whose terminal is the
//! object's own leaf ([`FixedLeaf::table`] for a contraction's vector). The
//! terminals are the level's outgoing owed claims ([`OwedClaim`]), one per
//! object, in first-call order; the cubes' folds run on the level's one
//! round schedule (§5), and [`OwedPlan`] hands the level each cube's statement,
//! claims, matrices and leaves.

use morps_core::claim::{MatClaim, MatrixId};
use morps_field::ZipEq;

use crate::recursion::sc::Owed;
use crate::wiring::padded::Coord;
use morps_core::claim::{DeferredCall, OwedClaim};
use morps_core::sym::{Claim, Leaf};
use morps_sumcheck::accumulate::MatrixMleLeaf;
use morps_sumcheck::fold::{FoldOutput, FoldStatement};
use morps_sumcheck::matrix::{BitColumn, FoldMatrixProver};

use morps_iop::keccak::region::fixed::FixedLeaf;

/// **One object a child's calls read, as the level folds it**: the
/// prover's face and the verifier's.
#[derive(Clone, Copy)]
pub struct OwedObject<'a> {
    /// The object as a fold's matrix, at the cubes its calls read:
    /// `(ν_r, ν_c)` with `ν_r + ν_c` the call's inputs, rows first.
    pub matrix: &'a dyn FoldMatrixProver,
    /// Its leaf: what a native verifier answers the fold's terminal with.
    /// Its id, param and digest name the object ([`DeferredCall::of`]).
    pub leaf: &'a dyn Leaf,
}

/// A child's objects, owned: built from what its deferred calls are
/// answered from (its matrices as leaves, its deferred vectors), one per
/// distinct call ([`DeferredCall`]), in the order given.
pub struct Objects<'a> {
    objects: Vec<(Face<'a>, Answer<'a>)>,
}

/// The prover's face of one object.
enum Face<'a> {
    /// A matrix, as its leaf holds it.
    Matrix(&'a dyn FoldMatrixProver),
    /// A contraction's pulled-back table, `F₂`-valued ([`Tables`]).
    Table(Table),
}

/// A contraction's table, by its call.
type Table = std::sync::Arc<(DeferredCall, BitColumn)>;

/// **The contractions' tables of one child's files**: each
/// `keccak.fixed_contract` call's [`FixedLeaf::table`], by call, made by the
/// first statement over the files (a setup's) and read by every later one
///. A function of the files and the calls, which are the shape's.
#[derive(Default)]
pub struct Tables(std::sync::OnceLock<std::sync::Arc<[Table]>>);

impl Tables {
    /// The tables of `calls`' contractions, answered from `deferred`: those
    /// of the first use's calls made then and kept, any other made here and
    /// handed back beside them (a statement over several groups' files,
    /// `docs/lowering.md` §5.8).
    fn of(&self, deferred: &crate::recursion::honest::Deferred<'_>, calls: &[DeferredCall]) -> Result<(std::sync::Arc<[Table]>, Vec<Table>), String> {
        let made = |c: &DeferredCall| -> Result<Option<Table>, String> {
            Ok(match deferred.answer(c)? {
                Answer::Contract(l) => Some(std::sync::Arc::new((c.clone(), l.table()))),
                Answer::Matrix(_) => None,
            })
        };
        if self.0.get().is_none() {
            let first: Vec<Table> = calls.iter().map(made).filter_map(Result::transpose).collect::<Result<_, _>>()?;
            let _ = self.0.set(first.into());
        }
        let held = self.0.get().cloned().ok_or("the contractions' tables are not made")?;
        let extra = calls.iter().filter(|c| !held.iter().any(|t| t.0 == **c)).map(made).filter_map(Result::transpose).collect::<Result<_, _>>()?;
        Ok((held, extra))
    }

    /// These tables, shared: for files of the same objects (a level's own
    /// files at its fixed point are its children's).
    pub fn shared(&self) -> Self {
        Self(self.0.get().cloned().map(std::sync::OnceLock::from).unwrap_or_default())
    }
}

/// **The verifier's face of one object** a deferred call reads
/// ([`crate::recursion::honest::Deferred::answer`]): its leaf.
pub enum Answer<'a> {
    /// `level.matrix_mle`.
    Matrix(MatrixMleLeaf<'a>),
    /// `keccak.fixed_contract`.
    Contract(FixedLeaf<'a>),
}

impl Answer<'_> {
    /// The leaf.
    pub fn leaf(&self) -> &dyn Leaf {
        match self {
            Answer::Matrix(l) => l,
            Answer::Contract(l) => l,
        }
    }
}

impl<'a> Objects<'a> {
    /// The objects `calls` read, answered from `deferred`, each contraction's
    /// table `tables`' ([`Tables`]).
    ///
    /// # Errors
    ///
    /// If a call names an object `deferred` does not hold, or a contraction
    /// whose table `tables` did not make.
    pub fn new(deferred: &crate::recursion::honest::Deferred<'a>, calls: &[DeferredCall], tables: &Tables) -> Result<Self, String> {
        let (held, extra) = tables.of(deferred, calls)?;
        let objects = calls
            .iter()
            .map(|c| {
                let answer = deferred.answer(c)?;
                let face = match &answer {
                    Answer::Matrix(m) => Face::Matrix(m.matrix),
                    Answer::Contract(_) => Face::Table(
                        held.iter()
                            .chain(&extra)
                            .find(|t| t.0 == *c)
                            .cloned()
                            .ok_or_else(|| format!("{}: a contraction the files' tables do not hold", c.id))?,
                    ),
                };
                Ok((face, answer))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { objects })
    }

    /// The objects as a level takes them ([`super::selector::RegionStatement::owed`]).
    pub fn objects(&self) -> Vec<OwedObject<'_>> {
        self.objects
            .iter()
            .map(|(face, answer)| OwedObject {
                matrix: match face {
                    Face::Matrix(m) => *m,
                    Face::Table(t) => &t.1,
                },
                leaf: answer.leaf(),
            })
            .collect()
    }
}

/// The distinct objects `owed` names, in first-claim order: what a level's
/// [`super::selector::RegionStatement::owed`] must hold.
pub fn calls(owed: &[Owed]) -> Vec<DeferredCall> {
    let mut out: Vec<DeferredCall> = Vec::new();
    for o in owed {
        if !out.contains(&o.call) {
            out.push(o.call.clone());
        }
    }
    out
}

/// Where the level absorbs an object it takes itself, so where an owed
/// claim on it joins (`docs/recursion.md` §4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Absorb {
    /// The chain's accumulation of the round map, after the parent's
    /// claims on it.
    Chain,
    /// Fold `j` of the statement's round schedule — System step `j`'s
    /// `level.system` — among its committed streams.
    Fold(usize),
    /// The host of hosted matrix `host`: its row half rides the host's rounds
    /// after the incoming riders, its column half the lincheck (a late
    /// rider).
    Rows {
        /// The hosted matrix, config index.
        host: MatrixId,
    },
    /// The System step's own rounds and short sumcheck (its `R`).
    Short,
}

/// One object the level takes itself: its name, the level's own call on it
/// (an owed claim with the same call is on the same object at the same
/// cubes), and where it is absorbed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    /// Its name, for reports.
    pub name: &'static str,
    /// The level's own call on it.
    pub call: DeferredCall,
    /// Where a claim on it joins.
    pub absorb: Absorb,
}

/// **How the owed claims fold**: the objects, the level's own folds some
/// of them join, and the cubes the rest fold in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwedPlan {
    /// Each object, in first-claim order.
    pub calls: Vec<DeferredCall>,
    /// Per route the level names ([`OwedPlan::of`]), in its order: the owed
    /// claims that join it.
    pub joins: Vec<Joined>,
    /// One fold a cube, in the order of the cube's first object: the
    /// objects no host takes.
    pub folds: Vec<Cube>,
}

/// The owed claims that join one of the level's own routes: the route, the
/// object's row count, and the claims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Joined {
    /// The route they join.
    pub route: Route,
    /// `ν_r` of the host's object, where a claim's point splits.
    pub rows: usize,
    /// The owed claims, by index (a `Z` cell), in claim order.
    pub claims: Vec<usize>,
}

/// **One fold of the owed claims**: its cube, its objects and its claims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cube {
    /// `(ν_r, ν_c)`.
    pub dims: (usize, usize),
    /// Its objects, by index into [`OwedPlan::calls`]; the fold's matrix `j`
    /// is `objects[j]`.
    pub objects: Vec<usize>,
    /// Its claims: the owed claim's index (a `Z` cell) and its matrix in
    /// the fold.
    pub claims: Vec<(usize, usize)>,
}

impl Cube {
    /// The fold's statement: every claim committed.
    fn statement(&self) -> FoldStatement {
        FoldStatement {
            n_matrices: self.objects.len(),
            dims: self.dims,
            matrix_of: self.claims.iter().map(|&(_, j)| j).collect(),
            n_committed: self.claims.len(),
            clear: morps_sumcheck::fold::PublicStream::Batched,
        }
    }

    /// The round scalars its fold sends, on the statement folds' schedule.
    pub fn scalars(&self) -> usize {
        (self.dims.0 + self.dims.1)
            * morps_sumcheck::fold::fold_scalars_per_round(self.claims.len(), self.claims.len(), morps_sumcheck::fold::PublicStream::Batched)
    }
}

impl OwedPlan {
    /// The plan for `owed` over `objects`, which must be its distinct objects
    /// in first-claim order ([`calls`]), each at a cube its claims' points
    /// fill. A claim on an object in `routes` joins its route, whichever
    /// group's child makes it (`docs/stacked-groups.md` §8), unless the
    /// route hosts its rows on `host_rows(absorb)` of them and the claim's
    /// rows past those are not the constant zero a claim row is padded
    /// with: such a claim, a cube's, folds in a cube (`docs/recursion.md`
    /// §4.3).
    ///
    /// # Errors
    ///
    /// If the objects are not the claims' own, in that order, or a claim's
    /// point is not its object's cube.
    pub fn of(owed: &[Owed], objects: &[OwedObject<'_>], routes: &[Route], host_rows: &dyn Fn(Absorb) -> Option<usize>) -> Result<Self, String> {
        let calls = calls(owed);
        let held: Vec<DeferredCall> = objects.iter().map(|o| DeferredCall::of(o.leaf)).collect::<Result<_, _>>()?;
        if held != calls {
            return Err(format!("the owed claims read {} objects, the level holds {} others or in another order", calls.len(), held.len()));
        }
        let dims: Vec<(usize, usize)> = objects.iter().map(|o| (o.matrix.nu_rows(), o.matrix.nu_cols())).collect();
        let mut joins: Vec<Joined> = routes.iter().map(|r| Joined { route: r.clone(), rows: 0, claims: Vec::new() }).collect();
        let mut folds: Vec<Cube> = Vec::new();
        for (k, o) in owed.iter().enumerate() {
            let i = calls.iter().position(|c| *c == o.call).expect("every call is listed");
            if o.point.len() != dims[i].0 + dims[i].1 {
                return Err(format!("owed claim {k}: a point of {} coordinates on a {:?} object", o.point.len(), dims[i]));
            }
            let padded = |rows: usize| o.point.get(rows..dims[i].0).is_some_and(|p| p.iter().all(|x| *x == Coord::Const(morps_core::F128::ZERO)));
            if let Some(h) = routes.iter().position(|r| r.call == o.call && host_rows(r.absorb).is_none_or(padded)) {
                joins[h].rows = dims[i].0;
                joins[h].claims.push(k);
                continue;
            }
            let f = match folds.iter().position(|f| f.dims == dims[i]) {
                Some(f) => f,
                None => {
                    folds.push(Cube { dims: dims[i], objects: Vec::new(), claims: Vec::new() });
                    folds.len() - 1
                }
            };
            let j = folds[f].objects.iter().position(|&x| x == i).unwrap_or_else(|| {
                folds[f].objects.push(i);
                folds[f].objects.len() - 1
            });
            folds[f].claims.push((k, j));
        }
        Ok(Self { calls, joins, folds })
    }

    /// The objects whose claims leave as owed claims: those no host takes, in
    /// first-claim order (the order of [`Self::outgoing_claims`]).
    pub fn outgoing(&self) -> Vec<DeferredCall> {
        self.outgoing_objects().map(|i| self.calls[i].clone()).collect()
    }

    /// The objects the cubes fold, by index into [`Self::calls`], in
    /// first-claim order.
    fn outgoing_objects(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.calls.len()).filter(|i| self.folds.iter().any(|f| f.objects.contains(i)))
    }

    /// How many owed claims join the route absorbed at `a`: none when the
    /// level names no such route.
    pub fn n_joined(&self, a: Absorb) -> usize {
        self.joined_claims(a).len()
    }

    /// The joined claims of the route absorbed at `a`: none when the level
    /// names no such route.
    fn joined_at(&self, a: Absorb) -> (usize, &[usize]) {
        self.joins.iter().find(|j| j.route.absorb == a).map_or((0, &[][..]), |j| (j.rows, j.claims.as_slice()))
    }

    /// The owed claims, by index, that join the route absorbed at `a`, in
    /// claim order, whole (for a host that takes a rider's row half).
    pub fn joined_claims(&self, a: Absorb) -> &[usize] {
        self.joined_at(a).1
    }

    /// The claims that join the fold absorbing at `a`, as both sides state
    /// them: tensor claims at the object's cubes, the value the `Z` cell as
    /// sent, committed.
    pub fn joined<V: Clone>(&self, a: Absorb, owed: &[Claim<V>]) -> Vec<MatClaim<V>> {
        let (rows, claims) = self.joined_at(a);
        claims.iter().map(|&k| MatClaim::of_claim(&owed[k], rows)).collect()
    }

    /// The cubes' fold statements, one per cube in [`Self::folds`]' order,
    /// every claim committed, run on the level's one round schedule
    /// (`docs/recursion.md` §5).
    pub fn statements(&self) -> Vec<FoldStatement> {
        self.folds.iter().map(Cube::statement).collect()
    }

    /// Each cube's claims as both sides state them, from `owed` (one per `Z`
    /// cell) at its cube's dims.
    pub fn cube_claims<V: Clone>(&self, owed: &[Claim<V>]) -> Vec<Vec<MatClaim<V>>> {
        self.folds.iter().map(|f| f.claims.iter().map(|&(k, _)| MatClaim::of_claim(&owed[k], f.dims.0)).collect()).collect()
    }

    /// **Each cube's matrices**, its objects' fold faces.
    pub fn matrices<'o>(&self, objects: &[OwedObject<'o>]) -> Vec<Vec<&'o dyn FoldMatrixProver>> {
        self.folds.iter().map(|f| f.objects.iter().map(|&i| objects[i].matrix).collect()).collect()
    }

    /// **Each cube's leaves**: its objects' own, what each terminal is.
    pub fn leaves<'o>(&self, objects: &[OwedObject<'o>]) -> Vec<Vec<&'o dyn Leaf>> {
        self.folds.iter().map(|f| f.objects.iter().map(|&i| objects[i].leaf).collect()).collect()
    }

    /// The outgoing owed claims from the cubes' fold outputs (in
    /// [`Self::folds`]' order): one per object no host takes, in first-claim
    /// order ([`Self::outgoing`]), its point its cube's and its value its
    /// terminal there.
    ///
    /// # Panics
    ///
    /// If `outs` is not one per cube.
    #[must_use = "the owed claims: hand them on"]
    pub fn outgoing_claims<V: Clone>(&self, outs: &[FoldOutput<V>]) -> Vec<OwedClaim<V>> {
        assert_eq!(outs.len(), self.folds.len(), "one fold output a cube");
        let mut out: Vec<Option<OwedClaim<V>>> = vec![None; self.calls.len()];
        for (f, o) in self.folds.iter().zip_eq(outs) {
            let point: Vec<V> = o.rho_rows.iter().chain(&o.rho_cols).cloned().collect();
            for (j, &i) in f.objects.iter().enumerate() {
                out[i] = Some(OwedClaim { call: self.calls[i].clone(), point: point.clone(), value: o.terminals[j].clone() });
            }
        }
        self.outgoing_objects().map(|i| out[i].take().expect("every outgoing object is in a fold")).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wiring::padded::Coord;
    use morps_core::F128;
    use morps_core::channel::{Prover, Verifier};
    use morps_core::sym::{Native, Plain};
    use morps_core::testing::SplitMix;
    use morps_sumcheck::matrix::DenseMatrix;

    const LABEL: &[u8] = b"morps-owed-join";

    /// A true claim on `m` at a random point `rows ‖ cols`.
    fn claim(r: &mut SplitMix, m: &DenseMatrix) -> Claim<F128> {
        let point = r.point(m.nu_rows + m.nu_cols);
        let eval = m.mle(&point[..m.nu_rows], &point[m.nu_rows..]);
        Claim { point, eval }
    }

    /// An owed claim on an object the level folds itself joins that fold, and
    /// the fold checks it (`docs/recursion.md` §4.3): of three
    /// owed claims, two on the host's `A` join its fold beside a committed
    /// child claim and a clear own claim, and `B`'s folds in its own cube and
    /// alone leaves as owed. The honest fold lands on `Ã`; a moved joined
    /// value or point coordinate is refused, as is a prover that joins a false
    /// claim.
    #[test]
    fn a_joined_owed_claim_is_checked_by_its_hosts_fold() {
        let mut r = SplitMix(0x701E);
        let (a, b) = (DenseMatrix::random(&mut r, 3, 2), DenseMatrix::random(&mut r, 2, 2));
        let (la, lb) = (MatrixMleLeaf { matrix: &a, digest: [1; 32] }, MatrixMleLeaf { matrix: &b, digest: [2; 32] });
        let objects = [OwedObject { matrix: &a, leaf: &la }, OwedObject { matrix: &b, leaf: &lb }];
        let (ca, cb) = (DeferredCall::of(&la).expect("a's call"), DeferredCall::of(&lb).expect("b's call"));
        let owed = vec![claim(&mut r, &a), claim(&mut r, &b), claim(&mut r, &a)];
        let shape: Vec<Owed> =
            [&ca, &cb, &ca].iter().zip(&owed).map(|(&c, cl)| Owed { call: c.clone(), point: vec![Coord::Const(F128::ZERO); cl.point.len()] }).collect();

        let route = Route { name: "A", call: ca.clone(), absorb: Absorb::Fold(0) };
        let plan = OwedPlan::of(&shape, &objects, std::slice::from_ref(&route), &|_| None).expect("the plan");
        assert_eq!(plan.joins, [Joined { route, rows: 3, claims: vec![0, 2] }], "A's two claims join its host");
        assert_eq!(plan.folds.len(), 1, "B folds in a cube of its own");
        assert_eq!(plan.folds[0].claims, [(1, 0)]);
        assert_eq!(plan.outgoing(), vec![cb], "only B leaves as an owed claim");
        assert_eq!((plan.n_joined(Absorb::Fold(0)), plan.n_joined(Absorb::Fold(1))), (2, 0), "no route past the list takes a claim");

        // The host: a child's committed claim, the two joined, then a
        // clear one of the host's own.
        let child = MatClaim::of_claim(&claim(&mut r, &a), 3);
        let own = MatClaim::of_claim(&claim(&mut r, &a), 3);
        let stmt = FoldStatement::one_matrix((3, 2), 3, 4, morps_sumcheck::fold::PublicStream::Batched);
        let prove = |joined: &[Claim<F128>]| {
            let all: Vec<MatClaim> = std::iter::once(child.clone()).chain(plan.joined(Absorb::Fold(0), joined)).chain(std::iter::once(own.clone())).collect();
            let mut p = Prover::new(LABEL, Plain);
            let _ = morps_sumcheck::fold::prove(&stmt, &[&a], &all, &mut p);
            p.log().to_vec()
        };
        let check = |bytes: &[u8], joined: &[Claim<F128>]| {
            let all: Vec<MatClaim<F128>> =
                std::iter::once(child.clone()).chain(plan.joined(Absorb::Fold(0), joined)).chain(std::iter::once(own.clone())).collect();
            let mut v = Verifier::new(LABEL, Native, morps_core::wire::ProofReader::new(bytes));
            // The claims are handed in: assumed fixed (a level reads them
            // under its cap).
            morps_sumcheck::fold::check("the owed claims' host fold", &stmt, &morps_core::claim::MapVal::assume_fixed(&all[..]), &[&la], &mut v)
                .map(|o| morps_core::claim::MapVal::read_out(&o))
        };
        let log = prove(&owed);
        assert_eq!(log.len(), 16 * 5 * (3 + 2), "one scalar a round a committed claim, two for the batch");
        let out = check(&log, &owed).expect("the honest fold");
        assert_eq!(out.terminals[0], a.mle(&out.rho_rows, &out.rho_cols), "the terminal is A's");

        let mut moved = owed.clone();
        moved[2].eval += F128::ONE;
        assert_eq!(
            check(&log, &moved).err(),
            Some(morps_core::VerifyError::Reject { at: "the owed claims' host fold", index: 2 }),
            "a joined claim's value moved"
        );
        let mut moved = owed.clone();
        moved[0].point[4] += F128::ONE;
        assert_eq!(
            check(&log, &moved).err(),
            Some(morps_core::VerifyError::Reject { at: "the owed claims' host fold", index: 1 }),
            "a joined claim's point moved"
        );
        let mut false_claim = owed.clone();
        false_claim[0].eval += F128::ONE;
        let proved = morps_core::honesty::dishonest(|| prove(&false_claim));
        assert_eq!(
            check(&proved, &false_claim).err(),
            Some(morps_core::VerifyError::Reject { at: "the owed claims' host fold", index: 1 }),
            "a prover joined a false claim"
        );
    }
}
