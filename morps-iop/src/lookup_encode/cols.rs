//! The column-fold sumcheck: fold the queried columns by the child's
//! row-fold weights `eq(α, ·)`, `α` child data, to the claimed sum the
//! query check starts from ([`super::query`]), handing a claim on `Cols` at
//! `(r, α_q)` to the `PCS.Cols` tile. `Cols` is laid out `x + 2^ν·q`, zero
//! past the committed rows.
//!
//! Entry points: [`prove_children`] over a [`BoundCols`] and
//! [`run_cols_children`] (over [`Domain`]), one stream a child at its own
//! `α`. The eq-stripped rounds, the outgoing value and `α`'s coordinate
//! order are (docs/additive-encode-mle.md §5); at arity `K`
//! (docs/recursion.md §10.4).

use morps_core::channel::{Count, Message, Prover, Shape, Sink, Tag, Verifier, message};
use morps_core::sym::{Arith, Domain, Sinks, Source};
use morps_core::{F128, VerifyError};
use morps_field::ZipEq;

use morps_core::mle::{EqSuffix, fold_low_in_place};
use morps_field::kernels::Acc256;

use morps_core::sym::Claim;
use morps_field::eq_table;

message!(
    /// One eq-stripped linear round: `q(1) − q(0)` of the round's linear
    /// `q`: the column fold's rounds. Registry tag `0x07`.
    ColsEqTail, Tag::ColsEqTail, { q1 }
);

/// The column fold's shape: `var = ν` round messages.
pub const COLS: Shape = Shape::new(&[(ColsEqTail::KIND, Count::Var)]);

/// `C(x) = Σ_q eq(α_q, q) · Cols(x, q)`: the columns with the query axis
/// bound.
fn bind_queries(cols: &[F128], alpha_q: &[F128], nu: usize) -> Vec<F128> {
    let rows = 1usize << nu;
    let w = eq_table(alpha_q);
    let mut c = vec![F128::ZERO; rows];
    for (col, &wq) in cols.chunks_exact(rows).zip_eq(&w) {
        morps_field::kernels::axpy(&mut c, wq, col);
    }
    c
}

/// The children's columns with the query axis bound and each child's sum:
/// `C_c(x) = Σ_q eq(α_q, q)·Cols(x, q, c)` and `σ_c = Σ_x eq(α_c, x)·C_c(x)`.
/// A caller sends the sums ([`Self::sums`]) before [`prove_children`] runs.
pub struct BoundCols {
    tables: Vec<Vec<F128>>,
    sums: Vec<F128>,
}

impl BoundCols {
    /// Bind the query axis of `cols` (laid out `x + 2^ν·(q + 2^k·c)`) at
    /// `alpha_q`, and sum each child's table against `eq(α_c, ·)`.
    ///
    /// # Panics
    ///
    /// If the children's `α` differ in length, there is no row bit, or the table
    /// is not their columns.
    pub fn new(cols: &[F128], alphas: &[&[F128]], alpha_q: &[F128]) -> Self {
        let (k_n, nu) = (alphas.len(), alphas[0].len());
        assert!(nu >= 1 && alphas.iter().all(|a| a.len() == nu), "column fold: the children's row bits");
        let per = 1usize << (nu + alpha_q.len());
        assert_eq!(cols.len(), per * k_n, "column fold: table size");
        let tables: Vec<Vec<F128>> = (0..k_n).map(|j| bind_queries(&cols[j * per..(j + 1) * per], alpha_q, nu)).collect();
        let sums = tables.iter().zip_eq(alphas).map(|(cj, a)| morps_core::mle::eq_dot(a, cj)).collect();
        Self { tables, sums }
    }

    /// Each child's `σ_c`, in child order.
    pub fn sums(&self) -> &[F128] {
        &self.sums
    }
}

/// The column fold of `K` children (`docs/recursion.md`
/// §10.4): one stream per child, each eq-stripped at its own committed
/// `α_c`, on shared rounds (each round child 0's message, child 1's, …, then
/// one challenge), from its own sum `σ_c` ([`BoundCols::sums`]) to its own
/// claim on `Cols` at `(r, α_q, c)`. The streams are never combined, so a
/// false `σ_c` is caught by its own stream. `bound` is built at the same
/// `alphas` ([`BoundCols::new`]). Returns each child's claim.
#[must_use = "each child's claim on Cols: hand them on"]
pub fn prove_children<S: Sinks>(ch: &mut Prover<S>, bound: BoundCols, alphas: &[&[F128]], alpha_q: &[F128]) -> Vec<Claim> {
    let (k_n, nu) = (alphas.len(), alphas[0].len());
    let mut c = bound.tables;
    assert_eq!(c.len(), k_n, "column fold: one bound table a child");
    let r = ch.run_phase(COLS, nu * k_n, |k| {
        let mut r = Vec::with_capacity(nu);
        // Each child's `eq(α_{>i}, ·)`, advanced a coordinate a round.
        let mut rest: Vec<EqSuffix> = alphas.iter().map(|a| EqSuffix::new(&a[1..])).collect();
        for i in 0..nu {
            for (cj, e) in c.iter().zip_eq(&rest) {
                // `q(b) = Σ_j eq(α_{>i}, j) · C(b + 2j)`, the child's own
                // rows still free above bit `i`.
                let mut q1 = Acc256::zero();
                for (p, &w) in cj.as_chunks::<2>().0.iter().zip_eq(e.table()) {
                    q1.mac(w, p[0] + p[1]);
                }
                k.message(ColsEqTail::new([q1.reduce()]));
            }
            let x = k.challenge();
            for cj in &mut c {
                fold_low_in_place(cj, x);
            }
            if i + 1 < nu {
                rest.iter_mut().for_each(EqSuffix::advance);
            }
            r.push(x);
        }
        r
    });
    c.iter().enumerate().map(|(j, cj)| Claim { point: child_point(&r, alpha_q, j, k_n), eval: cj[0] }).collect()
}

/// Child `j`'s claim point on `Cols`, `r ‖ α_q ‖ bits(j)` over `k_n`
/// children: the child on top, both sides.
fn child_point<V: Arith>(r: &[V], alpha_q: &[V], j: usize, k_n: usize) -> Vec<V> {
    r.iter().chain(alpha_q).cloned().chain(morps_core::mle::index_point(j, k_n.trailing_zeros() as usize)).collect()
}

/// [`prove_children`]'s walk in any domain: each child's stream from
/// `sums[c]` at `alphas[c]`. Emits no relation; returns each child's claim
/// on `Cols` at `(r, α_q, c)`.
///
/// # Errors
///
/// If there is no row bit, the children's `α` differ in length, or the wire
/// is not the shape's.
pub fn run_cols_children<D: Domain>(v: &mut Verifier<D>, sums: &[D::Val], alphas: &[&[D::Val]], alpha_q: &[D::Val]) -> Result<Vec<Claim<D::Val>>, VerifyError> {
    let (k_n, nu) = (alphas.len(), alphas.first().map_or(0, |a| a.len()));
    if nu == 0 || sums.len() != k_n || alphas.iter().any(|a| a.len() != nu) {
        return Err("column fold: no row bits, or the children's differ".into());
    }
    let (r, evals) = v.run_phase(COLS, nu * k_n, |src| {
        let mut sigma = sums.to_vec();
        let mut r = Vec::with_capacity(nu);
        for i in 0..nu {
            let wires = (0..k_n).map(|_| src.message::<ColsEqTail>()).collect::<Result<Vec<_>, _>>()?;
            let x = src.challenge();
            for ((s, a), w) in sigma.iter_mut().zip_eq(alphas).zip_eq(&wires) {
                *s = morps_core::round::eq_round_claim(&a[i], s, &w[..ColsEqTail::ARITY], &x);
            }
            r.push(x);
        }
        Ok((r, sigma))
    })?;
    Ok(evals.into_iter().enumerate().map(|(j, eval)| Claim { point: child_point(&r, alpha_q, j, k_n), eval }).collect())
}

#[cfg(test)]
mod tests {
    use morps_core::audit::audit;
    use morps_core::sym::{Native, Plain as PlainSinks, assume_fixed};
    use morps_core::testing::Xorshift;
    use morps_core::trace::Trace;
    use morps_sumcheck::linrows::Scalar;

    use super::*;
    use morps_core::mle::eval_mle;

    /// The fold at one child: [`prove_children`] over one table.
    fn prove<S: Sinks>(ch: &mut Prover<S>, cols: &[F128], alpha: &[F128], alpha_q: &[F128]) -> Claim {
        prove_children(ch, BoundCols::new(cols, &[alpha], alpha_q), &[alpha], alpha_q).remove(0)
    }

    /// The fold at one child, in any domain: [`run_cols_children`] over
    /// one stream.
    fn run_cols<D: Domain>(v: &mut Verifier<D>, sum: &D::Val, alpha: &[D::Val], alpha_q: &[D::Val]) -> Result<Claim<D::Val>, VerifyError> {
        Ok(run_cols_children(v, std::slice::from_ref(sum), &[alpha], alpha_q)?.remove(0))
    }

    /// [`run_cols`] at `Native` over values handed in (`σ`, `α`, `α_q`:
    /// nothing in the fragment fixes them), its claim read out.
    fn native_cols(v: &mut Verifier<Native>, sum: F128, alpha: &[F128], alpha_q: &[F128]) -> Claim {
        let fx = |x: &[F128]| x.iter().map(|&y| assume_fixed(y)).collect::<Vec<_>>();
        let c = run_cols(v, &assume_fixed(sum), &fx(alpha), &fx(alpha_q)).expect("the walk itself decides nothing");
        Claim { point: c.point.iter().map(|x| **x).collect(), eval: *c.eval }
    }

    /// Whether a claim is true of the `Cols` table (what the `PCS.Cols` tile
    /// discharges).
    fn holds(cols: &[F128], c: &Claim) -> bool {
        c.eval == eval_mle(cols, &c.point)
    }

    /// Send scalars as one run, standing in for the lookup-encode's claimed sum
    /// and the fold's row challenges, so the verifier holds them as domain
    /// values.
    fn send_header<S: Sinks>(ch: &mut Prover<S>, vals: &[F128]) -> Vec<F128> {
        ch.run_phase(HEADER, vals.len(), |k| vals.iter().map(|&x| k.message(Scalar::new([x])).s).collect())
    }

    const HEADER: Shape = Shape::new(&[(Scalar::KIND, Count::Var)]);

    fn read_header<D: Domain>(v: &mut Verifier<D>, n: usize) -> Vec<D::Val> {
        v.run_phase(HEADER, n, |src| (0..n).map(|_| Ok(src.scalar::<Scalar>()?)).collect()).expect("header")
    }

    /// The degree audit: with `σ` a message and `α` as messages, degree 2 in
    /// messages; with `α` in `z`, degree 1 in messages and 1 in cells.
    #[test]
    fn the_traced_run_is_degree_two_in_messages() {
        for nu in [1usize, 2, 5] {
            let mut rng = Xorshift(0xC015_0002 + nu as u64);
            let log_q = 2;
            let cols: Vec<F128> = (0..1usize << (nu + log_q)).map(|_| rng.f128()).collect();
            let alpha: Vec<F128> = (0..nu).map(|_| rng.f128()).collect();
            let alpha_q: Vec<F128> = (0..log_q).map(|_| rng.f128()).collect();
            // `Σ_x eq(α, x)·C(x)` is `C̃(α)`.
            let sigma = eval_mle(&bind_queries(&cols, &alpha_q, nu), &alpha);

            for alpha_in_z in [false, true] {
                let mut header_vals = vec![sigma];
                if !alpha_in_z {
                    header_vals.extend_from_slice(&alpha);
                }
                let mut p = Prover::new(b"cols-trace", PlainSinks);
                send_header(&mut p, &header_vals);
                let honest = prove(&mut p, &cols, &alpha, &alpha_q);

                let mut t = Verifier::new(b"cols-trace", Trace::new(), morps_core::wire::ProofReader::new(p.log()));
                let inputs = read_header(&mut t, header_vals.len());
                let a: Vec<_> = if alpha_in_z {
                    (0..nu as u32).map(|k| assume_fixed(t.domain_mut().z_cell(k).expect("trace has z cells"))).collect()
                } else {
                    inputs[1..].to_vec()
                };
                let aq: Vec<_> = alpha_q.iter().map(|&x| t.lift(x)).collect();
                let claim = run_cols(&mut t, &inputs[0], &a, &aq).expect("traced run");
                if !alpha_in_z {
                    assert_eq!(claim.eval.value(), honest.eval);
                }
                t.domain_mut().output(claim.eval.get());
                let audit = audit(&t.into_domain().take_tape());
                audit.hidden_degree_bounds().unwrap_or_else(|e| panic!("nu = {nu}, z = {alpha_in_z}: {e}"));
                assert!(audit.checks.is_empty(), "no relation is emitted");
                let w = audit.worst();
                let want = if alpha_in_z { (1, 1) } else { (2, 0) };
                assert_eq!((w.msg, w.z), want, "nu = {nu}, z = {alpha_in_z}");
            }
        }
    }

    /// The deployed child's shape (`ν = 5`, 31 live rows) end to end.
    #[test]
    fn the_deployed_shape() {
        let (nu, log_q, live) = (5usize, 6usize, 31usize);
        let mut rng = Xorshift(0xC015_0005);
        let mut cols = vec![F128::ZERO; 1usize << (nu + log_q)];
        for q in 0..1usize << log_q {
            for x in 0..live {
                cols[x + (q << nu)] = rng.f128();
            }
        }
        let alpha: Vec<F128> = (0..nu).map(|_| rng.f128()).collect();
        let alpha_q: Vec<F128> = (0..log_q).map(|_| rng.f128()).collect();
        let mut point = alpha.clone();
        point.extend_from_slice(&alpha_q);
        let sigma = eval_mle(&cols, &point);

        let mut p = Prover::new(b"cols-deployed", PlainSinks);
        let claim = prove(&mut p, &cols, &alpha, &alpha_q);
        assert_eq!(p.log().len(), 16 * nu, "one element per round");
        let mut v = Verifier::new(b"cols-deployed", Native, morps_core::wire::ProofReader::new(p.log()));
        let got = native_cols(&mut v, sigma, &alpha, &alpha_q);
        assert_eq!(got, claim);
        assert!(holds(&cols, &claim));
        let mut v = Verifier::new(b"cols-deployed", Native, morps_core::wire::ProofReader::new(p.log()));
        let wrong = native_cols(&mut v, sigma + F128::ONE, &alpha, &alpha_q);
        assert!(!holds(&cols, &wrong), "a wrong σ leaves a false claim");

        // Two children on shared rounds: every element moved, the stream cut
        // and extended, and a prover lying at every message
        // (`morps_core::testing::tamper`); the verdict is the walk and each
        // child's claim, checked against the two children's table.
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let other: Vec<F128> = (0..nu).map(|_| rng.f128()).collect();
        let alphas: [&[F128]; 2] = [&alpha, &other];
        let two: Vec<F128> = cols.iter().copied().chain((0..cols.len()).map(|_| rng.f128())).collect();
        let sums = BoundCols::new(&two, &alphas, &alpha_q).sums().to_vec();
        let run = || {
            let mut p = Prover::new(b"cols-sweep", PlainSinks);
            let _ = prove_children(&mut p, BoundCols::new(&two, &alphas, &alpha_q), &alphas, &alpha_q);
            p.log().to_vec()
        };
        let verify = |b: &[u8]| -> Result<(), VerifyError> {
            let mut v = Verifier::new(b"cols-sweep", Native, morps_core::wire::ProofReader::new(b));
            let fx = |x: &[F128]| x.iter().map(|&y| assume_fixed(y)).collect::<Vec<_>>();
            let (s, a0, a1, aq) = (fx(&sums), fx(&alpha), fx(&other), fx(&alpha_q));
            let claims = run_cols_children(&mut v, &s, &[&a0, &a1], &aq)?;
            v.finish()?;
            if !claims.iter().all(|c| holds(&two, &Claim { point: c.point.iter().map(|x| **x).collect(), eval: *c.eval })) {
                return Err(VerifyError::Setup("a child's Cols claim".into()));
            }
            Ok(())
        };
        let (log, rec) = record(run);
        sweep("cols wire", &log, &Cells::sent(&rec, 0), Plan::Full, verify).assert_sound();
        lie_sweep("cols lies", Plan::Full, &[], run, |b: &Vec<u8>| verify(b)).assert_sound();
    }
}
