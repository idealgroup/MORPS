use crate::matrix::{DenseMatrix, OffsetLifted};
use morps_core::claim::coords_in_host_order;
use morps_core::sym::{Native, Plain};

/// A fold's relation 0 refusing.
const FOLD: morps_core::VerifyError = morps_core::VerifyError::Reject { at: "fold", index: 0 };

/// The clear verifier: public claims lifted as constants, [`check`] at
/// [`Native`].
fn verify(stmt: &FoldStatement, claims: &[MatClaim], mats: &[&dyn FoldMatrixProver], v: &mut Verifier<Native>) -> Result<FoldOutput, morps_core::VerifyError> {
    let lifted = super::public_claims(claims, &Native);
    super::check("fold", stmt, &lifted, &dyn_leaves(&leaves_of(mats)), v).map(|o| o.map(|x| **x))
}

/// [`check`] at [`Native`] over claims a handle fixed, read out.
fn verify_fixed(
    stmt: &FoldStatement,
    claims: &[MatClaim<morps_core::sym::Fixed<F128>>],
    mats: &[&dyn FoldMatrixProver],
    v: &mut Verifier<Native>,
) -> Result<FoldOutput, morps_core::VerifyError> {
    super::check("fold", stmt, claims, &dyn_leaves(&leaves_of(mats)), v).map(|o| o.read_out())
}

/// The terminals' leaves: each matrix under a placeholder digest,
/// which a native run never reads.
fn leaves_of<'a>(mats: &[&'a dyn FoldMatrixProver]) -> Vec<MatrixMleLeaf<'a>> {
    mats.iter().map(|m| MatrixMleLeaf { matrix: *m, digest: [0u8; 32] }).collect()
}
fn dyn_leaves<'a>(ls: &'a [MatrixMleLeaf<'a>]) -> Vec<&'a dyn Leaf> {
    ls.iter().map(|l| l as &dyn Leaf).collect()
}

use super::claim::term_weight;
use super::*;
use crate::accumulate::MatrixMleLeaf;
use morps_core::mle::eq_at;
use morps_core::testing::{SplitMix, bound};
use morps_core::wire::ProofReader;

/// A test's claim with the matrix it is on: a claim does not name
/// its matrix, so a test that routes claims keeps the index beside it.
#[derive(Clone, Debug)]
struct On {
    m: usize,
    c: MatClaim,
}
impl std::ops::Deref for On {
    type Target = MatClaim;
    fn deref(&self) -> &MatClaim {
        &self.c
    }
}
impl std::ops::DerefMut for On {
    fn deref_mut(&mut self) -> &mut MatClaim {
        &mut self.c
    }
}
/// The claims alone, as the engine takes them.
fn bare(claims: &[On]) -> Vec<MatClaim> {
    claims.iter().map(|o| o.c.clone()).collect()
}
fn honest_claim(s: &mut SplitMix, m: &DenseMatrix, idx: usize) -> On {
    let row_point = s.point(m.nu_rows);
    let col_point = s.point(m.nu_cols);
    let value = m.mle(&row_point, &col_point);
    On { m: idx, c: MatClaim::tensor(MatPoint::new(&row_point, &col_point), value) }
}
/// `n_committed` leading claims keep per-claim streams; the rest batch.
fn stmt_of(n: usize, dims: (usize, usize), claims: &[On], n_committed: usize) -> FoldStatement {
    FoldStatement { n_matrices: n, dims, matrix_of: claims.iter().map(|c| c.m).collect(), n_committed, clear: PublicStream::Batched }
}
fn prove_clear(mats: &[&dyn FoldMatrixProver], claims: &[On], label: &'static [u8]) -> Vec<u8> {
    let dims = (mats[0].nu_rows(), mats[0].nu_cols());
    let stmt = stmt_of(mats.len(), dims, claims, 0);
    let claims = bare(claims);
    let mut p = Prover::over(bound(label, &(&stmt, &claims)), Plain);
    let _ = prove(&stmt, mats, &claims, &mut p);
    p.log().to_vec()
}
/// A fold's stream is its scalars, sixteen bytes apiece, in send order
/// (`docs/proof-format.md` §3.2).
fn verify_clear(mats: &[&dyn FoldMatrixProver], claims: &[On], log: &[u8], label: &'static [u8]) -> Result<FoldOutput, morps_core::VerifyError> {
    let dims = (mats[0].nu_rows(), mats[0].nu_cols());
    let stmt = stmt_of(mats.len(), dims, claims, 0);
    let claims = bare(claims);
    let mut v = Verifier::over(bound(label, &(&stmt, &claims)), Native, ProofReader::new(log));
    let out = verify_fixed(&stmt, &public_claims(&claims, &Native), mats, &mut v)?;
    v.finish()?;
    Ok(out)
}

/// A claim's value from the definition, `Σ_{r,c} eq(row, r)·w(c)·M[r][c]`
/// with `w` the full column weight (extra terms included), written out
/// cell by cell rather than through `col_weight`.
fn direct_value(m: &DenseMatrix, cl: &MatClaim) -> F128 {
    let er = eq_table(cl.at.rows());
    let weight = |point: &[F128], weight: &ColWeight<F128>, c: usize| {
        let table = weight.table().map(|t| (t.lo_bit, t.dense()));
        let (lo, log) = table.as_ref().map_or((0, 0), |(lo, t)| (*lo, t.len().trailing_zeros() as usize));
        let mut wc = F128::ONE;
        for (l, &p) in point.iter().enumerate() {
            if l >= lo && l < lo + log {
                continue;
            }
            let bit = F128::from_u128(((c >> l) & 1) as u128);
            wc *= F128::ONE + p + bit;
        }
        if let Some((_, t)) = &table {
            wc *= t[(c >> lo) & (t.len() - 1)];
        }
        wc
    };
    let mut acc = F128::ZERO;
    for (r, &wr) in er.iter().enumerate() {
        for c in 0..1usize << m.nu_cols {
            let mut wc = weight(cl.at.cols(), &cl.weight, c);
            for t in &cl.extra {
                let zeros = vec![F128::ZERO; m.nu_cols];
                let tp: &[F128] = t.point.coords().unwrap_or(&zeros);
                wc += t.scale * weight(tp, &t.weight, c);
            }
            acc += wr * wc * m.entries[(r << m.nu_cols) | c];
        }
    }
    acc
}

/// A dense table as a claim holds it: its nonzero entries.
fn dense_table(lo_bit: usize, table: Vec<F128>) -> SparseTable<F128> {
    SparseTable::from_dense(lo_bit, table, |x| x.is_zero())
}

/// `weight`'s table with `delta` added at block value `i`.
fn tamper(weight: &mut ColWeight<F128>, i: usize, delta: F128) {
    let ColWeight::Table(t) = weight else { panic!("a table claim") };
    let mut d = t.dense();
    d[i] += delta;
    *t = dense_table(t.lo_bit, d);
}

fn table_claim(s: &mut SplitMix, m: &DenseMatrix, idx: usize, lo_bit: usize, log: usize) -> On {
    let row_point = s.point(m.nu_rows);
    let mut col_point = s.point(m.nu_cols);
    for p in &mut col_point[lo_bit..lo_bit + log] {
        *p = F128::ZERO;
    }
    let table: Vec<F128> = (0..1usize << log).map(|_| s.f128()).collect();
    let mut cl = MatClaim::tensor(MatPoint::new(&row_point, &col_point), F128::ZERO).with_table(dense_table(lo_bit, table));
    cl.value = direct_value(m, &cl);
    On { m: idx, c: cl }
}

/// `term_weight` is the per-entry formula, with and without a table
/// block: `eq(point, c)` outside the block times the block's table entry.
#[test]
fn term_weight_is_the_per_entry_formula() {
    let mut s = SplitMix(0x7E12);
    let nu = 7usize;
    let point = s.point(nu);
    let table = s.point(8);
    for (tab, weight) in [(None, ColWeight::Tensor), (Some(&table), ColWeight::Table(dense_table(2, table.clone())))] {
        let got = term_weight(&TermPoint::At(point.clone()), &weight, nu, F128::ONE);
        let (lo, log) = tab.map_or((0, 0), |_| (2, 3));
        for (c, g) in got.iter().enumerate() {
            let mut w = F128::ONE;
            for (l, &p) in point.iter().enumerate() {
                if l < lo || l >= lo + log {
                    w *= if (c >> l) & 1 == 1 { p } else { F128::ONE + p };
                }
            }
            if let Some(t) = tab {
                w *= t[(c >> lo) & (t.len() - 1)];
            }
            assert_eq!(*g, w, "entry {c}");
        }
    }
}

/// A claim whose column weight is a tensor outside a 3-bit block and an
/// arbitrary table inside it (a folded chain layer's χ bracket) proves and
/// verifies beside a tensor claim on the same matrix, and the terminal is
/// the direct MLE at the landing point.
#[test]
fn a_table_block_claim_folds_to_the_right_terminal() {
    let mut seed = SplitMix(0x7AB1E);
    let (nu_r, nu_c) = (2usize, 5usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let claims = vec![table_claim(&mut seed, &m0, 0, 1, 3), honest_claim(&mut seed, &m0, 0)];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let log = prove_clear(&mats, &claims, b"fold-table");
    assert_eq!(log.len(), 16 * 2 * (nu_r + nu_c), "one batched stream");
    let out = verify_clear(&mats, &claims, &log, b"fold-table").expect("verifies");
    assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols));
}

/// A table that is an eq tensor over its block is the tensor claim, with
/// a byte-identical wire.
#[test]
fn a_table_that_is_an_eq_tensor_is_the_tensor_claim() {
    let mut seed = SplitMix(0x7AB1F);
    let (nu_r, nu_c) = (2usize, 4usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let tensor = honest_claim(&mut seed, &m0, 0);
    let (lo, log) = (1usize, 2usize);
    let mut as_table = tensor.clone();
    as_table.weight = ColWeight::Table(dense_table(lo, eq_table(&tensor.at.cols()[lo..lo + log])));
    for p in &mut as_table.at.cols_mut()[lo..lo + log] {
        *p = F128::ZERO;
    }
    assert_eq!(direct_value(&m0, &as_table), tensor.value, "same claim");
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    // Different claim data binds differently: compare the round scalars,
    // proving both without observing the claims.
    let dims = (nu_r, nu_c);
    let run = |cl: &MatClaim| {
        let claims = vec![cl.clone()];
        let stmt = FoldStatement::one_matrix(dims, 0, 1, PublicStream::Batched);
        let mut p = Prover::over(bound(b"fold-eqtab", &stmt), Plain);
        let _ = prove(&stmt, &mats, &claims, &mut p);
        p.log().to_vec()
    };
    assert_eq!(run(&tensor), run(&as_table), "byte-identical round scalars");
}

/// A sparse phase two ([`FoldTable::Sparse`]) is the dense one: a matrix
/// of a few nonzeros offering its second-phase table by entry, beside a
/// dense one, under committed claims (two sharing a point with a claim on
/// the dense matrix, one at its own point, held split) and clear claims on
/// both: the same scalars, point and terminals as held dense, and it
/// verifies.
#[test]
fn a_sparse_phase_two_is_the_dense_one() {
    struct ByEntry<'a>(&'a DenseMatrix);
    impl FoldMatrixProver for ByEntry<'_> {
        fn nu_rows(&self) -> usize {
            self.0.nu_rows
        }
        fn nu_cols(&self) -> usize {
            self.0.nu_cols
        }
        fn apply(&self, w: &[F128]) -> Vec<F128> {
            self.0.apply(w)
        }
        fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
            self.0.apply_transpose(w)
        }
        fn transpose_eq_table(&self, w: &crate::eqmat::EqSum) -> FoldTable {
            let t = self.0.transpose_eq(w);
            FoldTable::sparse(self.0.nu_cols, t.into_iter().enumerate().map(|(c, v)| (c as u64, v)).collect())
        }
    }
    let mut seed = SplitMix(0x5BA5E);
    let (nu_r, nu_c) = (3usize, 7usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let mut m1 = DenseMatrix { nu_rows: nu_r, nu_cols: nu_c, entries: vec![F128::ZERO; 1 << (nu_r + nu_c)] };
    for _ in 0..20 {
        let at = (seed.word() as usize) % m1.entries.len();
        m1.entries[at] = seed.f128();
    }
    let mut claims = vec![honest_claim(&mut seed, &m1, 1), honest_claim(&mut seed, &m1, 1), honest_claim(&mut seed, &m0, 0)];
    let c0 = claims[0].at.cols().to_vec();
    claims[2].at.cols_mut().copy_from_slice(&c0);
    claims[2].value = m0.mle(claims[2].at.rows(), claims[2].at.cols());
    claims.extend([honest_claim(&mut seed, &m1, 1), honest_claim(&mut seed, &m0, 0)]);
    let stmt = stmt_of(2, (nu_r, nu_c), &claims, 3);
    let run = |mats: &[&dyn FoldMatrixProver]| {
        let mut p = Prover::over(bound(b"fold-sparse", &stmt), Plain);
        let out = prove(&stmt, mats, &bare(&claims), &mut p);
        (out, p.log().to_vec())
    };
    let by_entry = ByEntry(&m1);
    let ((out, bytes), (dense, want)) = (run(&[&m0, &by_entry]), run(&[&m0, &m1]));
    assert_eq!(bytes, want, "the wire");
    assert_eq!((&out.rho_rows, &out.rho_cols, &out.terminals), (&dense.rho_rows, &dense.rho_cols, &dense.terminals));
    let lifted = public_claims(&bare(&claims), &Native);
    let mut v = Verifier::over(bound(b"fold-sparse", &stmt), Native, ProofReader::new(&bytes));
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0, &m1];
    let _ = check("fold", &stmt, &lifted, &dyn_leaves(&leaves_of(&mats)), &mut v).expect("verifies");
}

/// A closed-form fold is the dense fold: a matrix offering its closed form
/// that no clear claim reads folds its committed claims as riders, with no
/// table; the wire, point, terminals and later transcript equal the dense
/// fold's, clear and masked, committed claims alone and beside clear ones,
/// on a matrix a clear claim also reads, and on the degenerate cubes.
#[test]
fn a_closed_form_fold_is_the_dense_fold() {
    /// The dense matrix, its extension as a formula.
    struct Formula(DenseMatrix);
    impl ClosedMle for Formula {
        fn mle(&self, row: &[F128], col: &[F128]) -> F128 {
            self.0.mle(row, col)
        }
    }
    /// The same matrix, both faces, counting the applies a fold asks
    /// of its tables.
    struct WithClosed<'a>(&'a DenseMatrix, std::sync::atomic::AtomicUsize);
    impl FoldMatrixProver for WithClosed<'_> {
        fn nu_rows(&self) -> usize {
            self.0.nu_rows
        }
        fn nu_cols(&self) -> usize {
            self.0.nu_cols
        }
        fn apply(&self, w: &[F128]) -> Vec<F128> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.0.apply(w)
        }
        fn apply_transpose(&self, w: &[F128]) -> Vec<F128> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.0.apply_transpose(w)
        }
        fn closed_mle(&self) -> Option<Box<dyn ClosedMle>> {
            let m = DenseMatrix { nu_rows: self.0.nu_rows, nu_cols: self.0.nu_cols, entries: self.0.entries.clone() };
            Some(Box::new(Formula(m)))
        }
    }
    let mut seed = SplitMix(0xC105ED);
    for dims in [(3usize, 4usize), (4, 0), (0, 3)] {
        let (m0, m1) = (DenseMatrix::random(&mut seed, dims.0, dims.1), DenseMatrix::random(&mut seed, dims.0, dims.1));
        // Committed: three on m0 (two at one point), one on m1; then
        // the clear claims, per case.
        let mut committed = vec![honest_claim(&mut seed, &m0, 0), honest_claim(&mut seed, &m0, 0)];
        committed.push(committed[0].clone());
        committed[2].at.cols_mut().copy_from_slice(&seed.point(dims.1));
        committed[2].value = m0.mle(committed[2].at.rows(), committed[2].at.cols());
        committed.push(honest_claim(&mut seed, &m1, 1));
        let clear_on_m1 = vec![honest_claim(&mut seed, &m1, 1), honest_claim(&mut seed, &m1, 1)];
        let clear_on_m0 = vec![honest_claim(&mut seed, &m0, 0)];
        for (case, clear) in [("committed only", vec![]), ("beside clear", clear_on_m1.clone()), ("read clear too", clear_on_m0)] {
            let mut claims = committed.clone();
            claims.extend(clear);
            let n_c = committed.len();
            let stmt = stmt_of(2, dims, &claims, n_c);
            let clear_run = |mats: &[&dyn FoldMatrixProver]| {
                let mut p = Prover::over(bound(b"fold-closed", &stmt), Plain);
                let out = prove(&stmt, mats, &bare(&claims), &mut p);
                (p.log().to_vec(), out, p.challenge())
            };
            let formula = WithClosed(&m0, std::sync::atomic::AtomicUsize::new(0));
            let (closed, dense): ([&dyn FoldMatrixProver; 2], [&dyn FoldMatrixProver; 2]) = ([&formula, &m1], [&m0, &m1]);
            {
                let (a, b) = (clear_run(&closed), clear_run(&dense));
                let what = format!("{dims:?}, {case}");
                assert_eq!(a.0, b.0, "{what}: the wire");
                assert_eq!(
                    (&a.1.rho_rows, &a.1.rho_cols, &a.1.terminals),
                    (&b.1.rho_rows, &b.1.rho_cols, &b.1.terminals),
                    "{what}: the point and the terminals"
                );
                assert_eq!(a.2, b.2, "{what}: the transcript past the fold");
            }
            // Only a clear claim on it makes the fold build its tables.
            let read_clear = claims[n_c..].iter().any(|c| c.m == 0);
            assert_eq!(formula.1.load(std::sync::atomic::Ordering::Relaxed) > 0, read_clear, "{dims:?}, {case}: which face the fold took");
            let (bytes, out, _) = clear_run(&closed);
            assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols), "the closed terminal is the matrix's");
            let lifted = public_claims(&bare(&claims), &Native);
            let mut v = Verifier::over(bound(b"fold-closed", &stmt), Native, ProofReader::new(&bytes));
            let _ = check("fold", &stmt, &lifted, &dyn_leaves(&leaves_of(&dense)), &mut v).expect("verifies");
        }
    }
}

/// Two column terms, one claim: a claim carrying a second term (a scaled
/// tensor with its own table over another block, a χ layer's round-constant
/// offset beside its bracket) proves and verifies, and the terminal is the
/// direct MLE; the value is checked against the definition cell by cell.
#[test]
fn a_claim_with_an_extra_column_term_folds_to_the_right_terminal() {
    let mut seed = SplitMix(0x7AB21);
    let (nu_r, nu_c) = (2usize, 6usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let mut cl = table_claim(&mut seed, &m0, 0, 3, 3);
    let mut point = seed.point(nu_c);
    for p in &mut point[..2] {
        *p = F128::ZERO;
    }
    let table = vec![F128::ONE, F128::ZERO, F128::ZERO, F128::ONE];
    cl.extra.push(ColTerm { scale: seed.f128(), point: TermPoint::At(point), weight: ColWeight::Table(dense_table(0, table)) });
    cl.value = direct_value(&m0, &cl);
    let claims = vec![cl, honest_claim(&mut seed, &m0, 0)];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let log = prove_clear(&mats, &claims, b"fold-extra");
    let out = verify_clear(&mats, &claims, &log, b"fold-extra").expect("verifies");
    assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols));
}

/// The phase-one table of a weight of eq terms
/// ([`super::prove::phase_one_table`]) against the dense weight applied
/// ([`col_weight`], the definition), entry for entry: extras restating the
/// claim's point (merged to one term, the matrix's `apply_eq_live`), extras
/// that cancel it (no term), and extras at another point or the origin
/// (the dense apply). The merged claim then proves and verifies to the
/// direct MLE.
#[test]
fn a_phase_one_table_of_eq_terms_is_the_dense_weight_applied() {
    let mut seed = SplitMix(0x7AB2E);
    let (nu_r, nu_c) = (5usize, 6usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let dense = |cl: &MatClaim| m0.apply(&col_weight(cl, nu_c, F128::ONE));
    let table = |cl: &MatClaim| {
        let mut t = super::prove::phase_one_table(&m0, cl, nu_c).live().to_vec();
        t.resize(1usize << nu_r, F128::ZERO);
        t
    };
    let term = |scale: F128, point: TermPoint<F128>| ColTerm { scale, point, weight: ColWeight::Tensor };
    let base = honest_claim(&mut seed, &m0, 0);
    let col = base.at.cols().to_vec();
    let (a, b) = (seed.f128(), seed.f128());
    let cases: Vec<(&str, MatClaim, usize)> = vec![
        ("one point", base.c.clone().with_term(term(a, TermPoint::At(col.clone()))).with_term(term(b, TermPoint::At(col.clone()))), 1),
        ("cancelled", base.c.clone().with_term(term(F128::ONE, TermPoint::At(col.clone()))), 0),
        ("two points", base.c.clone().with_term(term(a, TermPoint::At(seed.point(nu_c)))), 2),
        ("origin", base.c.clone().with_term(term(b, TermPoint::Origin)), 2),
    ];
    for (name, cl, n_terms) in &cases {
        assert_eq!(super::claim::col_terms(cl, nu_c).map(|t| t.terms.len()), Some(*n_terms), "{name}: merged terms");
        assert_eq!(table(cl), dense(cl), "{name}: the phase-one table");
    }
    // End to end: the merged claim at its true value proves and verifies.
    let mut cl = On { m: 0, c: cases[0].1.clone() };
    cl.c.value = direct_value(&m0, &cl);
    let claims = vec![cl, honest_claim(&mut seed, &m0, 0)];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let log = prove_clear(&mats, &claims, b"fold-eq-terms");
    let out = verify_clear(&mats, &claims, &log, b"fold-eq-terms").expect("verifies");
    assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols));
}

/// A tampered extra term — its scale, or an entry of its table — is
/// caught by the closing check.
#[test]
fn a_tampered_extra_term_is_rejected() {
    let mut seed = SplitMix(0x7AB22);
    let (nu_r, nu_c) = (2usize, 6usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let mut cl = table_claim(&mut seed, &m0, 0, 3, 3);
    let point = vec![F128::ZERO; nu_c];
    let table = vec![F128::ONE, F128::ZERO, F128::ONE, F128::ONE];
    cl.extra.push(ColTerm { scale: seed.f128(), point: TermPoint::At(point), weight: ColWeight::Table(dense_table(0, table)) });
    cl.value = direct_value(&m0, &cl);
    let claims = vec![cl];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let log = prove_clear(&mats, &claims, b"fold-extra-tamper");
    let mut bad = claims.clone();
    bad[0].extra[0].scale += F128::ONE;
    assert_eq!(verify_clear(&mats, &bad, &log, b"fold-extra-tamper").err(), Some(FOLD), "scale");
    let mut bad = claims.clone();
    tamper(&mut bad[0].extra[0].weight, 1, F128::ONE);
    assert_eq!(verify_clear(&mats, &bad, &log, b"fold-extra-tamper").err(), Some(FOLD), "table entry");
}

/// A tampered table entry is caught: the verifier's closing check
/// evaluates the table's extension itself.
#[test]
fn a_tampered_table_entry_is_rejected() {
    let mut seed = SplitMix(0x7AB20);
    let (nu_r, nu_c) = (2usize, 5usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let claims = vec![table_claim(&mut seed, &m0, 0, 2, 3)];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let log = prove_clear(&mats, &claims, b"fold-tamper");
    let mut bad = claims.clone();
    tamper(&mut bad[0].weight, 3, F128::ONE);
    assert_eq!(verify_clear(&mats, &bad, &log, b"fold-tamper").err(), Some(FOLD));
}

/// Two matrices, two claims each, shared challenges: verify accepts, and
/// the terminals equal the direct MLE at the derived point
/// (docs/matrix-folding.md §3).
#[test]
fn differential_against_direct_mle() {
    let mut seed = SplitMix(0xF01D);
    let (nu_r, nu_c) = (3usize, 4usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let m1 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let claims = vec![honest_claim(&mut seed, &m0, 0), honest_claim(&mut seed, &m0, 0), honest_claim(&mut seed, &m1, 1), honest_claim(&mut seed, &m1, 1)];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0, &m1];
    let log = prove_clear(&mats, &claims, b"fold-test");
    let out = verify_clear(&mats, &claims, &log, b"fold-test").expect("honest folds must verify");
    assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols));
    assert_eq!(out.terminals[1], m1.mle(&out.rho_rows, &out.rho_cols));
}

/// Prover and verifier derive the same point, and the transcripts stay in
/// lockstep past the fold.
#[test]
fn prover_and_verifier_agree_on_the_point() {
    let mut seed = SplitMix(0xA6EE);
    let (nu_r, nu_c) = (2usize, 3usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let claims = vec![honest_claim(&mut seed, &m0, 0)];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let stmt = stmt_of(1, (nu_r, nu_c), &claims, 0);
    let mut tp = Prover::over(bound(b"fold-lock", &(&stmt, &bare(&claims))), Plain);
    let pout = prove(&stmt, &mats, &bare(&claims), &mut tp);
    let mut tv = Verifier::over(bound(b"fold-lock", &(&stmt, &bare(&claims))), Native, ProofReader::new(tp.log()));
    let out = verify_fixed(&stmt, &public_claims(&bare(&claims), &Native), &mats, &mut tv).expect("verifies");
    assert_eq!((out.rho_rows, out.rho_cols), (pout.rho_rows, pout.rho_cols));
    assert_eq!(tp.snapshot().challenge(), tv.challenge(), "lockstep");
}

/// Four claims of one matrix emit exactly one terminal.
#[test]
fn claims_of_one_matrix_merge_to_one_terminal() {
    let mut seed = SplitMix(0x3E26);
    let (nu_r, nu_c) = (2usize, 3usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let claims: Vec<On> = (0..4).map(|_| honest_claim(&mut seed, &m0, 0)).collect();
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let log = prove_clear(&mats, &claims, b"fold-test");
    let out = verify_clear(&mats, &claims, &log, b"fold-test").expect("merge case");
    assert_eq!(out.terminals.len(), 1);
}

/// A false incoming value must be caught: the chain seeded with the
/// lie cannot land on the terminal.
#[test]
fn false_claim_value_is_rejected() {
    let mut seed = SplitMix(0xFA15);
    let (nu_r, nu_c) = (3usize, 3usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let mut claims = vec![honest_claim(&mut seed, &m0, 0)];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let log = prove_clear(&mats, &claims, b"fold-test");
    claims[0].value += F128::ONE;
    assert_eq!(verify_clear(&mats, &claims, &log, b"fold-test").err(), Some(FOLD));
}

/// Corruption coverage: every wire scalar moved, the wire cut or
/// extended, and a dishonest prover lying at every scalar
/// ([`morps_core::testing::tamper`]), must be caught, every lie moving the next
/// challenge; so must a terminal leaf over the wrong matrix.
#[test]
fn corruption_coverage() {
    use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
    let mut seed = SplitMix(0xC0DE);
    let (nu_r, nu_c) = (2usize, 2usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let m1 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let claims = vec![honest_claim(&mut seed, &m0, 0), honest_claim(&mut seed, &m1, 1)];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0, &m1];
    let prove = || prove_clear(&mats, &claims, b"fold-test");
    let check = |bytes: &[u8]| verify_clear(&mats, &claims, bytes, b"fold-test").map(drop);
    let (log, rec) = record(prove);
    sweep("fold wire", &log, &Cells::sent(&rec, 0), Plan::Full, check).assert_sound();
    lie_sweep("fold lies", Plan::Full, &[], prove, |b: &Vec<u8>| check(b)).assert_sound();
    // A terminal is a leaf output: a leaf over another matrix lands
    // the chains on a value they do not reach.
    let other = DenseMatrix::random(&mut seed, nu_r, nu_c);
    for t in 0..mats.len() {
        let mut wrong = mats.clone();
        wrong[t] = &other;
        let stmt = stmt_of(2, (nu_r, nu_c), &claims, 0);
        let mut v = Verifier::over(bound(b"fold-test", &(&stmt, &bare(&claims))), Native, ProofReader::new(&log));
        assert_eq!(
            verify_fixed(&stmt, &public_claims(&bare(&claims), &Native), &wrong, &mut v).err(),
            Some(FOLD),
            "terminal {t} over the wrong matrix escaped"
        );
    }
}

/// The closure invariant (`docs/recursion.md` §6, why the count is
/// fixed): two level-1 proofs each emit one claim per matrix; level 2 folds
/// all four and emits again exactly one claim per matrix, correct against
/// the matrices.
#[test]
fn shape_fixed_point_two_depths() {
    let mut seed = SplitMix(0x5AFE);
    let (nu_r, nu_c) = (3usize, 3usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let m1 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0, &m1];

    let mut child_outputs = Vec::new();
    for run in 0..2u64 {
        let claims = vec![honest_claim(&mut seed, &m0, 0), honest_claim(&mut seed, &m0, 0), honest_claim(&mut seed, &m1, 1)];
        let label: &'static [u8] = if run == 0 { b"fold-lvl1-a" } else { b"fold-lvl1-b" };
        let log = prove_clear(&mats, &claims, label);
        let out = verify_clear(&mats, &claims, &log, label).unwrap();
        child_outputs.push(out);
    }

    let incoming: Vec<On> = child_outputs.iter().flat_map(|out| (0..2).map(move |m| On { m, c: out.claim(m) })).collect();
    assert_eq!(incoming.len(), 4, "arity-2 incoming shape");
    let log = prove_clear(&mats, &incoming, b"fold-lvl2");
    let out = verify_clear(&mats, &incoming, &log, b"fold-lvl2").expect("level 2 must accept its accumulators");
    assert_eq!(out.terminals.len(), 2);
    assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols));
    assert_eq!(out.terminals[1], m1.mle(&out.rho_rows, &out.rho_cols));
}

/// Identical claims share their stream, and a moved point coordinate in
/// the checked statement is caught (the transcript binds the claims).
#[test]
fn points_bind_through_the_transcript() {
    let mut seed = SplitMix(0x9017);
    let (nu_r, nu_c) = (2usize, 3usize);
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let base = honest_claim(&mut seed, &m0, 0);
    let claims = vec![base.clone(), base.clone()];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let log = prove_clear(&mats, &claims, b"fold-test");
    // Two identical clear claims share one batched stream: two
    // scalars per round, the slope and the intercept, however many
    // claims are batched into it.
    assert_eq!(log.len(), 16 * 2 * (nu_r + nu_c), "one batched stream, two scalars per round");
    let mut tampered = claims.clone();
    tampered[1].at.rows_mut()[0] += F128::ONE;
    assert_eq!(verify_clear(&mats, &tampered, &log, b"fold-test").err(), Some(FOLD), "a moved point must invalidate the run");
}

// ------------------------------------------------------ masked mode

/// Claim `k`'s cells: value, then the joint point columns first —
/// for dims (2, 1) that is `col[0], row[0], row[1]`.
#[test]
fn z_numbering_is_canonical() {
    let mut seed = SplitMix(0x2C0D);
    let m0 = DenseMatrix::random(&mut seed, 2, 1);
    let claims = vec![honest_claim(&mut seed, &m0, 0), honest_claim(&mut seed, &m0, 0)];
    let z = z_vector(&bare(&claims));
    let n = ZNumbering::uniform(2, (2, 1));
    assert_eq!(z.len(), n.cells());
    assert_eq!(z[n.value_slot(1) as usize], claims[1].value);
    assert_eq!(z[n.beta_slot(1, 0) as usize], claims[1].at.cols()[0]);
    assert_eq!(z[n.beta_slot(0, 1) as usize], claims[0].at.rows()[0]);
    assert_eq!(z[n.beta_slot(0, 2) as usize], claims[0].at.rows()[1]);
}

/// The derived point names variables by bit, independently of the engine:
/// a claim at a Boolean joint point is the entry `M[r][c]`
/// (`r = Σ row_point[k]·2^k`, `c = Σ col_point[k]·2^k`), the run verifies,
/// and round `i`'s message slot pairs with zeroizer coordinate `ν_tot−1−i`.
#[test]
fn points_name_bits_lsb_first() {
    let mut seed = SplitMix(0x1B17);
    let (nu_r, nu_c) = (2usize, 3usize);
    let nu_tot = nu_r + nu_c;
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let (r, c) = (2usize, 5usize);
    let bit = |x: usize, k: usize| F128::from_u128(((x >> k) & 1) as u128);
    let claim = MatClaim::tensor(
        MatPoint::new(&(0..nu_r).map(|k| bit(r, k)).collect::<Vec<_>>(), &(0..nu_c).map(|k| bit(c, k)).collect::<Vec<_>>()),
        m0.entries[(r << nu_c) | c],
    );
    assert_eq!(m0.mle(claim.at.rows(), claim.at.cols()), claim.value, "coordinate k is bit k");
    let betas = claim.at.betas();
    for (k, b) in betas.iter().enumerate().take(nu_tot) {
        assert_eq!(*b, bit((r << nu_c) | c, k), "joint point bit {k}");
    }
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let claims = vec![On { m: 0, c: claim }];
    let log = prove_clear(&mats, &claims, b"fold-bits");
    let out = verify_clear(&mats, &claims, &log, b"fold-bits").expect("verifies");
    assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols));
}

/// Ragged dims via the low-corner lift: a native matrix, a row-short one
/// and a both-short one. Short claims lift with their values unchanged,
/// the run verifies, and each lifted terminal satisfies the decider's
/// unlift relation.
#[test]
fn ragged_run_lifts_and_unlifts() {
    let mut seed = SplitMix(0x4A66);
    let master = (4usize, 5usize);
    let m0 = DenseMatrix::random(&mut seed, master.0, master.1); // native
    let m1 = DenseMatrix::random(&mut seed, 2, master.1); // row-short
    let m2 = DenseMatrix::random(&mut seed, 3, 3); // both-short
    let l1 = OffsetLifted::new(&m1, master.0, master.1, 0);
    let l2 = OffsetLifted::new(&m2, master.0, master.1, 0);

    // Lift sanity: values unchanged at lifted points.
    let short = honest_claim(&mut seed, &m2, 2);
    let lifted = lift_claim(&short, master);
    assert_eq!(lifted.value, short.value);
    assert_eq!(
        l2.apply(&eq_table(lifted.at.cols())).iter().zip(eq_table(lifted.at.rows()).iter()).map(|(&a, &e)| a * e).fold(F128::ZERO, |s, x| s + x),
        short.value,
        "the lifted MLE agrees at the lifted point"
    );

    let claims = vec![honest_claim(&mut seed, &m0, 0), On { m: 1, c: lift_claim(&honest_claim(&mut seed, &m1, 1), master) }, On { m: 2, c: lifted }];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0, &l1, &l2];
    let log = prove_clear(&mats, &claims, b"ragged");
    let out = verify_clear(&mats, &claims, &log, b"ragged").expect("ragged run verifies");

    // The decider's unlift, per lifted matrix: terminal =
    // Π(1+ρ_extra) · native M̃ at the restricted (low) point.
    let unlift = |inner: &DenseMatrix, t: F128| {
        let (nr, nc) = (inner.nu_rows, inner.nu_cols);
        let factor = eq_at(&out.rho_rows[nr..], 0) * eq_at(&out.rho_cols[nc..], 0);
        assert_eq!(t, factor * inner.mle(&out.rho_rows[..nr], &out.rho_cols[..nc]), "unlift relation");
    };
    assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols));
    unlift(&m1, out.terminals[1]);
    unlift(&m2, out.terminals[2]);

    // A lifted lie is still a lie.
    let mut bad = claims.clone();
    bad[2].value += F128::ONE;
    assert_eq!(verify_clear(&mats, &bad, &log, b"ragged").err(), Some(FOLD));
}

/// Arity-2 closure with ragged dims: two children each emit one
/// full-point claim per matrix (native and lifted); the parent folds them
/// back to one claim per matrix.
#[test]
fn ragged_shape_fixed_point() {
    let mut seed = SplitMix(0x4A67);
    let master = (3usize, 4usize);
    let m0 = DenseMatrix::random(&mut seed, master.0, master.1);
    let m1 = DenseMatrix::random(&mut seed, 2, 2);
    let l1 = OffsetLifted::new(&m1, master.0, master.1, 0);
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0, &l1];

    // Children: each level emits one claim per matrix at its own
    // full-length point.
    let child = |seed: &mut SplitMix, label: &'static [u8]| -> Vec<On> {
        let claims = vec![honest_claim(seed, &m0, 0), On { m: 1, c: lift_claim(&honest_claim(seed, &m1, 1), master) }];
        let log = prove_clear(&mats, &claims, label);
        let out = verify_clear(&mats, &claims, &log, label).expect("child verifies");
        (0..out.terminals.len()).map(|m| On { m, c: out.claim(m) }).collect()
    };
    let mut incoming = child(&mut seed, b"child-a");
    incoming.extend(child(&mut seed, b"child-b"));
    assert_eq!(incoming.len(), 4, "2 children × 2 matrices");

    let log = prove_clear(&mats, &incoming, b"parent");
    let out = verify_clear(&mats, &incoming, &log, b"parent").expect("parent folds ragged");
    assert_eq!(out.terminals.len(), 2, "one claim per matrix — closure holds");
    assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols));
    let factor = eq_at(&out.rho_rows[2..], 0) * eq_at(&out.rho_cols[2..], 0);
    assert_eq!(out.terminals[1], factor * m1.mle(&out.rho_rows[..2], &out.rho_cols[..2]), "the lifted matrix's outgoing claim unlifts at the decider");
}

/// `coords_from_host_order` and `coords_in_host_order` are inverse for
/// every order, and the host-order table's extension at the host-order
/// point is the original table's at the original point.
#[test]
fn a_host_order_round_trips_on_points() {
    let mut s = SplitMix(0x40D5);
    for order in [vec![2, 0, 3, 1], vec![3, 2, 1, 0], vec![0, 1, 2, 3]] {
        let n = order.len();
        let p = s.point(n);
        let h = coords_in_host_order(&p, &order);
        assert_eq!(coords_from_host_order(&h, &order), p, "{order:?}: in then from is not the identity");
        let q = s.point(n);
        assert_eq!(coords_in_host_order(&coords_from_host_order(&q, &order), &order), q, "{order:?}: from then in is not the identity");
        let t = s.point(1 << n);
        assert_eq!(
            morps_core::mle::eval_mle(&in_host_order(&t, &order), &h),
            morps_core::mle::eval_mle(&t, &p),
            "{order:?}: the permuted table at the permuted point moved"
        );
    }
}

/// A closed rider is a dense rider: the same scalars and running value,
/// round for round, over a random table, host order and challenges.
#[test]
fn a_closed_rider_sends_the_dense_rider_s_scalars() {
    let mut s = SplitMix(0xC105E);
    let order = [1usize, 3, 0, 2];
    let n = order.len();
    let table = s.point(1 << n);
    let beta_nat = s.point(n);
    let beta = coords_in_host_order(&beta_nat, &order);
    let sigma = morps_core::mle::eval_mle(&table, &beta_nat);

    let mut dense = Rider::new(in_host_order(&table, &order), beta.clone(), sigma);
    let t = table.clone();
    let o = order.to_vec();
    let mut closed = Rider::closed(Box::new(move |x: &[F128]| morps_core::mle::eval_mle(&t, &coords_from_host_order(x, &o))), beta, sigma);
    for i in 0..n {
        let (a, b) = (dense.scalar(), closed.scalar());
        assert_eq!(a, b, "round {i}: the closed rider sent a different scalar");
        let alpha = s.f128();
        dense.bind(&Challenge::new(alpha), a);
        closed.bind(&Challenge::new(alpha), b);
        assert_eq!(dense.value(), closed.value(), "round {i}: the running values parted");
    }
}

/// A sparse rider is a dense rider (docs/weighted-riders.md §3): the same
/// scalars and running value, round for round, at points with and without
/// coordinates in `{0, 1}`, over a sparse table, with a challenge of one;
/// and at a false claim's offset.
#[test]
fn a_sparse_rider_sends_the_dense_rider_s_scalars() {
    let mut s = SplitMix(0x5BA45E);
    let n = 6;
    let order: Vec<usize> = (0..n).rev().collect();
    for case in 0..6 {
        let table: Vec<F128> = (0..1usize << n).map(|i| if (i * 7 + case) % 3 == 0 { s.f128() } else { F128::ZERO }).collect();
        let mut beta = s.point(n);
        for i in (0..n).filter(|i| (case >> (i % 3)) & 1 == 1) {
            beta[i] = if i % 2 == 0 { F128::ZERO } else { F128::ONE };
        }
        let sigma = morps_core::mle::eval_mle(&table, &beta) + if case == 5 { F128::ONE } else { F128::ZERO };
        let entries: Vec<(u64, F128)> = table.iter().enumerate().filter(|e| !e.1.is_zero()).map(|(i, &v)| (i as u64, v)).collect();
        let mut dense = Rider::new(table.clone(), beta.clone(), sigma);
        let mut sparse = Rider::sparse(entries, &order, beta, sigma);
        for i in 0..n {
            let (a, b) = (dense.scalar(), sparse.scalar());
            assert_eq!(a, b, "case {case}, round {i}: the sparse rider sent a different scalar");
            let alpha = if i == 2 { F128::ONE } else { s.f128() };
            dense.bind(&Challenge::new(alpha), a);
            sparse.bind(&Challenge::new(alpha), b);
            assert_eq!(dense.value(), sparse.value(), "case {case}, round {i}: the running values parted");
        }
    }
}

/// `stmt_of` with its one clear claim sent eq-stripped ([`PublicStream::Stripped`]).
fn stripped_of(n: usize, dims: (usize, usize), claims: &[On], n_committed: usize) -> FoldStatement {
    FoldStatement { clear: PublicStream::Stripped, ..stmt_of(n, dims, claims, n_committed) }
}

/// **One clear tensor claim is one scalar a round** ([`PublicStream::Stripped`]):
/// beside a committed claim, the wire is two scalars a round, not three;
/// it verifies and lands on the matrix's terminal; a false clear value,
/// any wire scalar moved, and a clear claim that is not a tensor (a table
/// block) are each refused.
#[test]
fn a_stripped_clear_claim_is_one_scalar_a_round() {
    let mut seed = SplitMix(0x5791);
    let (nu_r, nu_c) = (3usize, 2usize);
    let nu_tot = nu_r + nu_c;
    let m0 = DenseMatrix::random(&mut seed, nu_r, nu_c);
    let claims = vec![honest_claim(&mut seed, &m0, 0), honest_claim(&mut seed, &m0, 0)];
    let mats: Vec<&dyn FoldMatrixProver> = vec![&m0];
    let stmt = stripped_of(1, (nu_r, nu_c), &claims, 1);
    assert_eq!(stmt.scalars_per_round(), 2);
    let run = |claims: &[On], log: Option<&[u8]>| -> (Vec<u8>, Result<FoldOutput, morps_core::VerifyError>) {
        let bare = bare(claims);
        let log = log.map(<[u8]>::to_vec).unwrap_or_else(|| {
            let mut p = Prover::over(bound(b"fold-stripped", &(&stmt, &bare)), Plain);
            let _ = prove(&stmt, &mats, &bare, &mut p);
            p.log().to_vec()
        });
        let mut v = Verifier::over(bound(b"fold-stripped", &(&stmt, &bare)), Native, ProofReader::new(&log));
        let out = verify_fixed(&stmt, &public_claims(&bare, &Native), &mats, &mut v).and_then(|o| v.finish().map(|_| o));
        (log, out)
    };
    let (log, out) = run(&claims, None);
    assert_eq!(log.len(), 16 * 2 * nu_tot, "one scalar a round each");
    let out = out.expect("verifies");
    assert_eq!(out.terminals[0], m0.mle(&out.rho_rows, &out.rho_cols));

    let mut lie = claims.clone();
    lie[1].value += F128::ONE;
    assert_eq!(run(&lie, Some(&log)).1.err(), Some(FOLD), "a false clear value");
    {
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let (log, rec) = record(|| run(&claims, None).0);
        let check = |b: &[u8]| run(&claims, Some(b)).1.map(drop);
        sweep("stripped fold wire", &log, &Cells::sent(&rec, 0), Plan::Full, check).assert_sound();
        lie_sweep("stripped fold lies", Plan::Full, &[], || run(&claims, None).0, |b: &Vec<u8>| check(b)).assert_sound();
    }
    let table = vec![claims[0].clone(), table_claim(&mut seed, &m0, 0, 0, 1)];
    let mut v = Verifier::over(bound(b"fold-stripped", &stmt), Native, ProofReader::new(&log));
    assert_eq!(verify(&stmt, &bare(&table), &mats, &mut v).unwrap_err(), morps_core::VerifyError::Setup("shape".into()), "a stripped claim is a tensor");
}

/// A [`StrippedStream`] whose bind computes the next scalar in its pass
/// ([`morps_core::kernels::round_pass`]) sends the unfused stream's scalars
/// ([`fold_top_par`], then [`Zeroizer::sum_top`] and the scalar over the
/// table), and holds the same table, round for round: serial and cut into
/// tasks on an eight-thread pool, a dense and a split zeroizer.
#[test]
fn a_fused_stripped_stream_is_the_unfused_one() {
    let mut s = SplitMix(0x57B1F);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    assert!(pool.install(|| morps_core::mle::par_cut(1 << 16)), "the test must reach the tasks");
    for n in [1usize, 2, 5, 13, 17] {
        let (table, beta) = (s.point(1 << n), s.point(n));
        let alphas = s.point(n);
        let (mut t, mut z) = (table.clone(), Zeroizer::new(&beta));
        let mut want = Vec::new();
        for &a in &alphas {
            z.sum_top();
            want.push(zeroized_scalar(&t, &z));
            fold_top_par(&mut t, a);
        }
        for threads in [1usize, 8] {
            let run = || {
                let mut st = StrippedStream::new(table.clone(), &beta);
                let got: Vec<F128> = alphas
                    .iter()
                    .map(|&a| {
                        let f = st.scalar();
                        st.bind(a);
                        f
                    })
                    .collect();
                (got, st.table().to_vec())
            };
            let got = if threads == 1 { run() } else { pool.install(run) };
            assert_eq!(got, (want.clone(), t.clone()), "n {n}, {threads} threads");
        }
    }
}
