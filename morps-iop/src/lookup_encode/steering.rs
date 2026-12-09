//! The steering zerocheck: the committed selectors wire Merkle paths. For
//! every (element, level, query) the gate `A + s·(A + B) + H = 0` says the
//! running digest `H` is the parent input's half `A` or `B` that selector
//! bit `s` names; at level 0 `H` is the query's leaf digest, so the
//! leaf-end weld is this protocol's.
//!
//! Entry points: [`prove`] (over [`Sink`]) and [`run_steering`] (over
//! [`Source`]), on [`SteeringTables`], leaving [`SteeringClaims`]: packed-point
//! claims ([`packing_point`], [`packing_scale`]) on the two parent halves,
//! the children and the leaf, and a bit-granular one on the selector.
//!
//! The gate, its layout and its claims are (docs/selector-level.md §2). The
//! zerocheck coordinates are drawn at the start of the run: the caller must
//! have bound everything the constraint mentions.

use morps_core::channel::{Prover, Sink, Verifier};
use morps_core::mle::{EqSuffix, eq_at, eval_mle, fold_low, fold_low_in_place, packing_point, packing_scale};
use morps_core::sym::{Arith, Constants, Domain, Sinks, Source};
use morps_core::{F128, VerifyError};
use morps_field::kernels::Acc256;

use super::RoundPoly;
use super::msg::{Evals, STEER};
use morps_core::channel::RoundPair;
use morps_core::sym::Claim;
use morps_sumcheck::linrows::Scalar;

use morps_field::LOG_PACKING;

/// Pack a table of bits, 128 at a time: entry `i` is
/// `Σ_u bits[128·i + u]·x^u`. Every input must be 0 or 1, and the length a
/// multiple of 128.
#[cfg(any(test, feature = "testing"))]
pub fn pack_bits(bits: &[F128]) -> Vec<F128> {
    assert!(bits.len().is_multiple_of(1 << LOG_PACKING), "a whole number of elements");
    bits.chunks(1 << LOG_PACKING)
        .map(|chunk| {
            let word = chunk.iter().enumerate().fold(0u128, |w, (u, v)| {
                assert!(*v == F128::ZERO || *v == F128::ONE, "a bit table holds bits");
                if *v == F128::ONE { w | (1u128 << u) } else { w }
            });
            F128::from_u128(word)
        })
        .collect()
}

/// The steering instance: dense packed tables in the module's layout. `sel`
/// has one entry per (level, query) at `d + L·q`; the path tables one per
/// (element, level, query) at `e + E·(d + L·q)`; the leaf table one per
/// (element, query) at `e + E·q`. The selector must be F₂-valued for the
/// packing argument.
#[derive(Clone, Debug)]
pub struct SteeringTables {
    /// Selector bit `s(q, d)`.
    pub sel: Vec<F128>,
    /// Parent input, left half: `A(q, d, e)`.
    pub parent_left: Vec<F128>,
    /// Parent input, right half: `B(q, d, e)`.
    pub parent_right: Vec<F128>,
    /// The leaf digest each path starts from: `Leaf(q, e)`, level 0's
    /// child.
    pub leaf: Vec<F128>,
    /// The child digest at levels `d ≥ 1`: `Children(q, d, e)`, node
    /// `(d − 1, q)`'s output. Zero at level 0, as the lifted tile reads.
    pub children: Vec<F128>,
}

impl SteeringTables {
    /// All-zero tables of `shape`.
    pub fn zeros(shape: PathShape) -> Self {
        let (nodes, e) = (shape.nodes(), 1usize << shape.log_bits);
        let z = |n: usize| vec![F128::ZERO; n];
        Self { sel: z(nodes), parent_left: z(e * nodes), parent_right: z(e * nodes), leaf: z(e * shape.queries()), children: z(e * nodes) }
    }

    /// The child digest the gate reads: `children`, plus `leaf` on level 0.
    pub fn child(&self) -> Vec<F128> {
        let w = self.children.len() / self.sel.len();
        let queries = self.leaf.len() / w;
        let levels = self.sel.len() / queries;
        let mut h = self.children.clone();
        for q in 0..queries {
            for e in 0..w {
                h[e + w * levels * q] += self.leaf[e + w * q];
            }
        }
        h
    }
}

/// The steering tables' layout (the module's "Layout"): `E = 2^log_bits`
/// elements a digest, `L = 2^log_levels` levels, `2^log_queries` queries.
/// Node `(d, q)` is slot `d + L·q` of the selector and its digest elements
/// `e + E·(d + L·q)` of a path table; query `q`'s leaf is `e + E·q`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathShape {
    /// `log₂ E`.
    pub log_bits: usize,
    /// `log₂ L`.
    pub log_levels: usize,
    /// `log₂` of the queries.
    pub log_queries: usize,
}

impl PathShape {
    /// The queries.
    pub fn queries(&self) -> usize {
        1 << self.log_queries
    }

    /// The nodes `(d, q)`: the selector's length.
    pub fn nodes(&self) -> usize {
        1 << (self.log_levels + self.log_queries)
    }

    /// The zerocheck's variables, `(e, d, q)`.
    pub fn vars(&self) -> usize {
        self.log_bits + self.log_levels + self.log_queries
    }

    /// Node `(d, q)`'s selector slot.
    pub fn slot(&self, d: usize, q: usize) -> usize {
        d + (q << self.log_levels)
    }

    /// Node `(d, q)`'s digest in a path table.
    pub fn digest(&self, d: usize, q: usize) -> std::ops::Range<usize> {
        let at = self.slot(d, q) << self.log_bits;
        at..at + (1 << self.log_bits)
    }

    /// Query `q`'s digest in the leaf table.
    pub fn leaf(&self, q: usize) -> std::ops::Range<usize> {
        q << self.log_bits..(q + 1) << self.log_bits
    }

    /// `d`: the level coordinates of a point `e ‖ d ‖ q`.
    pub fn levels_of<'p, V>(&self, point: &'p [V]) -> &'p [V] {
        &point[self.log_bits..self.log_bits + self.log_levels]
    }

    /// `e ‖ q`: the leaf table's point at a point `e ‖ d ‖ q`.
    pub fn leaf_of<V: Clone>(&self, point: &[V]) -> Vec<V> {
        point[..self.log_bits].iter().chain(&point[self.log_bits + self.log_levels..]).cloned().collect()
    }
}

/// The reduced claims, at points of public challenges. With
/// `r = (r_e, r_d, r_q)` the terminal point: `sel` is a plain claim at
/// `(r_d, r_q)`; `parent_left`, `parent_right` and `children` are
/// packed-point claims at `β ‖ r` (a Path tile's local point); `leaf` is a
/// packed-point claim at `β ‖ r_e ‖ r_q` (a leaf-digest tile's local point).
#[derive(Debug)]
#[must_use = "the steering run's reduced claims: discharge them or hand them on"]
pub struct SteeringClaims<V = F128> {
    /// The selector MLE on the `(d, q)` coordinates.
    pub sel: Claim<V>,
    /// `Path.Preimages.Left` at the full point.
    pub parent_left: Claim<V>,
    /// `Path.Preimages.Right` at the full point.
    pub parent_right: Claim<V>,
    /// The leaf digests at the `(element, query)` part of the point.
    pub leaf: Claim<V>,
    /// `Path.Children` at the full point.
    pub children: Claim<V>,
}

morps_core::map_val!(SteeringClaims { nested sel, nested parent_left, nested parent_right, nested leaf, nested children });

/// The five terminal evaluations of the packed tables at `r`, before
/// the packing scale.
struct Terminal<V> {
    sel: V,
    left: V,
    right: V,
    leaf: V,
    children: V,
}

/// The five claims from the terminal evaluations at the low-first point `r`,
/// over any ring, so the prover and every verifier domain state the same
/// claims.
fn claims_at<V: Arith>(k: Constants<V>, shape: PathShape, point: &[V], t: Terminal<V>) -> SteeringClaims<V> {
    let beta: Vec<V> = packing_point(LOG_PACKING).into_iter().map(|x| k.constant(x)).collect();
    let scale = k.constant(packing_scale(LOG_PACKING));
    let packed = |coords: Vec<V>, eval: &V| Claim { point: beta.iter().cloned().chain(coords).collect(), eval: scale.mul(eval) };
    SteeringClaims {
        sel: Claim { point: point[shape.log_bits..].to_vec(), eval: t.sel },
        parent_left: packed(point.to_vec(), &t.left),
        parent_right: packed(point.to_vec(), &t.right),
        leaf: packed(shape.leaf_of(point), &t.leaf),
        children: packed(point.to_vec(), &t.children),
    }
}

/// One zerocheck round over the working arrays `[A, B, H, s]` (the parent
/// halves, the child digest and the element-tiled selector, all of one
/// length): per pair,
/// the gate line `(A + s·(A+B) + H)(X)`, degree 2, weighted by the pair's
/// eq entry and accumulated unreduced. If `folding_challenge` is set, all
/// four arrays are folded in place first.
fn steer_fold(t: &mut [Vec<F128>; 4], beta: F128, eq_evals: &[F128], folding_challenge: Option<F128>, claimed_sum: F128) -> RoundPoly {
    let n = t[0].len();
    assert!(t.iter().all(|v| v.len() == n));
    let _ = (beta, claimed_sum);
    if let Some(alpha) = folding_challenge {
        assert!(n >= 4);
        for v in t.iter_mut() {
            fold_low_in_place(v, alpha);
        }
    }
    let [a, b, h, s] = &*t;
    let n = a.len();
    assert!(n >= 2 && n.is_power_of_two());
    assert_eq!(2 * eq_evals.len(), n);
    let (mut f0, mut f1) = (Acc256::zero(), Acc256::zero());
    for i in 0..n / 2 {
        let ad = a[2 * i] + a[2 * i + 1];
        let (abd, ab0) = (a[2 * i] + b[2 * i] + a[2 * i + 1] + b[2 * i + 1], a[2 * i] + b[2 * i]);
        let (s0, sd) = (s[2 * i], s[2 * i] + s[2 * i + 1]);
        let hd = h[2 * i] + h[2 * i + 1];
        let w = eq_evals[i];
        // gate(X) = (A0 + X·Ad) + (s0 + X·sd)((A+B)0 + X·(A+B)d) + (H0 + X·Hd)
        let mut cross = Acc256::zero();
        cross.mac(s0, abd);
        cross.mac(sd, ab0);
        f0.mac(w, ad + cross.reduce() + hd);
        f1.mac(w, sd * abd);
    }
    let f = [f0.reduce(), f1.reduce()];
    #[cfg(debug_assertions)]
    check_steer_claim(t, beta, eq_evals, claimed_sum, &f);
    f
}

/// Check the zerocheck relation `σ = u + β·f(1)` (u = S(0)) against the
/// working arrays. Debug builds only, outside a dishonest scope.
#[cfg(debug_assertions)]
fn check_steer_claim(t: &[Vec<F128>; 4], beta: F128, eq_evals: &[F128], claimed_sum: F128, f: &RoundPoly) {
    let [a, b, h, s] = t;
    let u = (0..a.len() / 2).map(|i| eq_evals[i] * (a[2 * i] + s[2 * i] * (a[2 * i] + b[2 * i]) + h[2 * i])).fold(F128::ZERO, |x, y| x + y);
    morps_core::honest_assert_eq!(claimed_sum, u + beta * (f[0] + f[1]));
}

// ------------------------------------------------------------ prover

/// Prove the steering zerocheck: draw `τ`, one Gruen round per variable, then
/// five evaluations (the parent halves, the child digest's leaf and
/// `Children` parts, the selector). `log_bits` is log₂ of the elements per
/// digest (`1` for 256 bits).
pub fn prove<S: Sinks>(ch: &mut Prover<S>, tables: &SteeringTables, log_bits: usize, log_levels: usize, log_queries: usize) -> SteeringClaims {
    let shape = PathShape { log_bits, log_levels, log_queries };
    let n = shape.vars();
    let w = 1usize << log_bits;
    assert!(n >= 1);
    assert_eq!(tables.sel.len(), shape.nodes());
    assert_eq!(tables.parent_left.len(), shape.nodes() * w);
    assert_eq!(tables.parent_right.len(), shape.nodes() * w);
    assert_eq!(tables.leaf.len(), shape.queries() * w);
    assert_eq!(tables.children.len(), shape.nodes() * w);
    assert!(
        (0..shape.queries()).all(|q| tables.children[shape.digest(0, q)].iter().all(|v| v.is_zero())),
        "Children is zero at level 0: the leaf is the level-0 child"
    );

    let (point, terminal) = ch.run_phase(STEER, n, |k| {
        let tau = k.challenges(n);

        // Tile the selector constantly over the element axis (the low
        // variables), so its terminal evaluation is s~ at the (d, q)
        // coordinates alone.
        let sv: Vec<F128> = tables.sel.iter().flat_map(|&s| std::iter::repeat_n(s, w)).collect();
        let mut work = [tables.parent_left.clone(), tables.parent_right.clone(), tables.child(), sv];

        // Round `r`'s table is `eq(τ_{>r}, ·)`.
        let mut eq = EqSuffix::new(&tau[1..]);
        let (challenges, sigma) = k.eq_rounds::<RoundPair>("steering", &tau, F128::ZERO, |r, chal, sigma| {
            if r > 0 {
                eq.advance();
            }
            (RoundPair::new(steer_fold(&mut work, tau[r], eq.table(), chal, sigma)), None)
        });
        let [av, bv, hv, sv] = work;

        // Bind the final variable to reach the gate's evaluations.
        let last = *challenges.last().unwrap();
        let a_eval = fold_low(&av, last)[0];
        let b_eval = fold_low(&bv, last)[0];
        let h_eval = fold_low(&hv, last)[0];
        let s_eval = fold_low(&sv, last)[0];
        morps_core::honest_assert_eq!(sigma, a_eval + s_eval * (a_eval + b_eval) + h_eval);

        // H is not sent: its two parts are, the leaf at (r_e, r_q) and
        // Children at r. Element 0 first: the schedule is the point.
        let point = challenges.into_point_low_first();
        let leaf_eval = eval_mle(&tables.leaf, &shape.leaf_of(&point));
        let children_eval = eval_mle(&tables.children, &point);
        debug_assert_eq!(h_eval, eq_at(shape.levels_of(&point), 0) * leaf_eval + children_eval);
        k.message(Evals::new([a_eval, b_eval]));
        k.message(Evals::new([leaf_eval, children_eval]));
        k.message(Scalar::new([s_eval]));
        let terminal = Terminal { sel: s_eval, left: a_eval, right: b_eval, leaf: leaf_eval, children: children_eval };
        (point, terminal)
    });

    claims_at(Constants::ring(), shape, &point, terminal)
}

// ---------------------------------------------------------- verifier

/// The steering arithmetic in the source's domain: draw `τ`, chain the
/// rounds, read the five evaluations, form
/// `H~ = eq(0, r_d)·Leaf~ + Children~`, and state the gate by `emit`. The
/// product `s·(A+B)` is the one degree-2 term.
fn steering_relation<S: Source>(src: &mut S, log_bits: usize, log_levels: usize, log_queries: usize) -> Result<SteeringClaims<S::Val>, VerifyError> {
    let shape = PathShape { log_bits, log_levels, log_queries };
    let tau = src.challenges(shape.vars());

    let (bound, sigma) = src.eq_rounds::<RoundPair>("steering", &tau, S::Val::zero())?;
    let ev = src.message::<Evals>()?;
    let [a_eval, b_eval] = [ev[0].clone(), ev[1].clone()];
    let ev = src.message::<Evals>()?;
    let [leaf_eval, children_eval] = [ev[0].clone(), ev[1].clone()];
    let s_eval = src.scalar::<Scalar>()?;

    // Element 0 first: the schedule is the point.
    let point = bound.into_point_low_first();

    // H~ = eq(0, r_d)·Leaf~ + Children~: the leaf on level 0, Children
    // above it.
    let z = eq_at(shape.levels_of(&point), 0);
    let h_eval = z.mul(&leaf_eval).add(&children_eval);

    // Terminal: σ = A~ + s~·(A~ + B~) + H~, i.e. the gate at the point.
    src.emit(sigma.add(&a_eval).add(&s_eval.mul(&a_eval.add(&b_eval))).add(&h_eval));

    let terminal = Terminal { sel: s_eval, left: a_eval, right: b_eval, leaf: leaf_eval, children: children_eval };
    Ok(claims_at(src.constants(), shape, &point, terminal))
}

/// Run the steering zerocheck in the caller's domain, returning the five
/// claims to discharge: `sel` against `PCS.Sel`, the parent halves against
/// `Path.Preimages`, `children` against `Path.Children`, and `leaf` against
/// the leaf digests.
pub fn run_steering<D: Domain>(v: &mut Verifier<D>, log_bits: usize, log_levels: usize, log_queries: usize) -> Result<SteeringClaims<D::Val>, VerifyError> {
    let n = log_bits + log_levels + log_queries;
    v.run_phase(STEER, n, |src| steering_relation(src, log_bits, log_levels, log_queries)).map_err(morps_core::error::at("steering"))
}

#[cfg(test)]
mod tests {
    use morps_core::channel::Message;
    use morps_core::sym::{Native, Plain};
    use morps_field::ZipEq;

    use super::*;
    use morps_core::testing::Xorshift;
    use morps_core::wire::ProofReader;
    use morps_field::eq_table;

    /// [`run_steering`] at `Native` from a run's bytes.
    fn check(label: &[u8], bytes: &[u8], (n_b, n_l, n_q): (usize, usize, usize)) -> Result<SteeringClaims, VerifyError> {
        let mut v = Verifier::new(label, Native, ProofReader::new(bytes));
        let out = run_steering(&mut v, n_b, n_l, n_q)?;
        v.finish()?;
        Ok(morps_core::claim::MapVal::map(&out, |x| **x))
    }

    /// The honest witness in miniature: per query a leaf digest and a random
    /// index; node `(d, q)` puts the running digest into the half the index bit
    /// selects, beside a random sibling. Only the first `real_levels` levels and
    /// `real_queries` queries are real; the rest of the tables is zero, the
    /// selector there `pad_sel`.
    fn instance(rng: &mut Xorshift, (n_b, n_l, n_q): (usize, usize, usize), (real_levels, real_queries): (usize, usize), pad_sel: F128) -> SteeringTables {
        let shape = PathShape { log_bits: n_b, log_levels: n_l, log_queries: n_q };
        let w = 1usize << n_b;
        let mut t = SteeringTables::zeros(shape);
        t.sel.fill(pad_sel);
        for qi in 0..real_queries {
            let index = rng.word() as usize;
            let mut running: Vec<F128> = (0..w).map(|_| rng.f128()).collect();
            t.leaf[shape.leaf(qi)].copy_from_slice(&running);
            for d in 0..real_levels {
                let s = (index >> d) & 1;
                t.sel[shape.slot(d, qi)] = if s == 1 { F128::ONE } else { F128::ZERO };
                for (pos, child) in shape.digest(d, qi).zip_eq(running.iter_mut()) {
                    if d > 0 {
                        t.children[pos] = *child;
                    }
                    let sib = rng.f128();
                    let (a, b) = if s == 0 { (*child, sib) } else { (sib, *child) };
                    t.parent_left[pos] = a;
                    t.parent_right[pos] = b;
                    // A stand-in for the node hash: the next level's child.
                    *child = a * b + F128::ONE;
                }
            }
        }
        t
    }

    const DIMS: (usize, usize, usize) = (1, 2, 2);

    /// Whether a run over `tables` fails to convince the verifier; the
    /// prover runs in a dishonest scope (its zerocheck sum is not zero).
    fn rejected(tables: &SteeringTables, (n_b, n_l, n_q): (usize, usize, usize)) -> bool {
        let mut p = Prover::new(b"steering-bad", Plain);
        let _ = morps_core::honesty::dishonest(|| prove(&mut p, tables, n_b, n_l, n_q));
        check(b"steering-bad", p.log(), (n_b, n_l, n_q)).err() == Some(VerifyError::Reject { at: "steering", index: 0 })
    }

    /// Roundtrip: the five claims are true of the packed tables at packed
    /// points, the selector claim is on `(d, q)` alone, and any tampered wire
    /// element or prover's lie is rejected.
    #[test]
    fn steering_prove_verify() {
        let mut rng = Xorshift(0x57EE_4146);
        let (n_b, n_l, n_q) = DIMS;
        let tables = instance(&mut rng, DIMS, (4, 4), F128::ZERO);

        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let mut pch = Prover::new(b"steering-test", Plain);
        let (claims, sent) = record(|| prove(&mut pch, &tables, n_b, n_l, n_q));
        let log = pch.log().to_vec();
        let verified = check(b"steering-test", &log, DIMS).unwrap();
        for (v, p) in [
            (&verified.sel, &claims.sel),
            (&verified.parent_left, &claims.parent_left),
            (&verified.parent_right, &claims.parent_right),
            (&verified.leaf, &claims.leaf),
            (&verified.children, &claims.children),
        ] {
            assert_eq!(v.point, p.point);
            assert_eq!(v.eval, p.eval);
        }

        // Claims are true of the table MLEs. The packed claims carry β
        // on seven coordinates and D on the value.
        let (beta, d) = (packing_point(LOG_PACKING), packing_scale(LOG_PACKING));
        let r = &claims.children.point[LOG_PACKING..];
        assert_eq!(&claims.children.point[..LOG_PACKING], &beta[..]);
        assert_eq!(claims.sel.point, r[n_b..]);
        assert_eq!(claims.sel.eval, eval_mle(&tables.sel, &claims.sel.point));
        assert_eq!(claims.parent_left.eval, d * eval_mle(&tables.parent_left, r));
        assert_eq!(claims.parent_right.eval, d * eval_mle(&tables.parent_right, r));
        assert_eq!(claims.children.eval, d * eval_mle(&tables.children, r));
        let leaf_r: Vec<F128> = r[..n_b].iter().chain(&r[n_b + n_l..]).copied().collect();
        assert_eq!(&claims.leaf.point[LOG_PACKING..], &leaf_r[..]);
        assert_eq!(claims.leaf.eval, d * eval_mle(&tables.leaf, &leaf_r));
        // The wire: the two pairs, then the selector.
        let (loc, at) = (sent.locator(), |at: usize| morps_core::wire::element_at(&log, at));
        assert_eq!(loc.count(Evals::TAG), 2, "STEER sends two Evals");
        let pair = loc.locate(Evals::TAG, 1).expect("the second pair");
        assert_eq!([at(pair), at(pair + 16)], [eval_mle(&tables.leaf, &leaf_r), eval_mle(&tables.children, r)]);
        assert_eq!(at(loc.locate(Scalar::TAG, 0).expect("the selector")), claims.sel.eval);
        // Every stream element moved, the stream cut and extended, and a
        // dishonest prover lying at every message
        // ([`morps_core::testing::tamper`]).
        let run = || {
            let mut p = Prover::new(b"steering-test", Plain);
            let _ = prove(&mut p, &tables, n_b, n_l, n_q);
            p.log().to_vec()
        };
        let verify = |b: &[u8]| check(b"steering-test", b, DIMS).map(drop);
        let (log, rec) = record(run);
        sweep("steering wire", &log, &Cells::sent(&rec, 0), Plan::Full, verify).assert_sound();
        lie_sweep("steering lies", Plan::Full, &[], run, |b: &Vec<u8>| verify(b)).assert_sound();
    }

    /// Packing moves bit `u` to `x^u`, and the packing point reads that
    /// back: `eq(β, u) = D·x^u`, the identity the packed claims rest on.
    #[test]
    fn packing_moves_bit_u_to_x_to_the_u() {
        let mut bits = vec![F128::ZERO; 256];
        bits[3] = F128::ONE;
        bits[128 + 70] = F128::ONE;
        let packed = pack_bits(&bits);
        assert_eq!(packed, vec![F128::from_u128(1u128 << 3), F128::from_u128(1u128 << 70)]);
        let e = eq_table(&packing_point(LOG_PACKING));
        let mut pow = F128::ONE;
        for v in e.iter().take(1 << LOG_PACKING) {
            assert_eq!(*v, packing_scale(LOG_PACKING) * pow);
            pow *= F128::from_u128(2);
        }
    }

    /// Padded levels and padded queries need no correction: every path
    /// and leaf cell there is zero, so the gate holds whatever the
    /// selector says — zero, one, or not a bit at all.
    #[test]
    fn padded_levels_and_queries_verify() {
        let (n_b, n_l, n_q) = DIMS;
        for (seed, pad) in [(1u64, F128::ZERO), (2, F128::ONE), (3, F128::from_u128(0x5eed))] {
            let mut rng = Xorshift(0x57EE_5000 + seed);
            let tables = instance(&mut rng, DIMS, (3, 3), pad);
            let mut p = Prover::new(b"steering-pad", Plain);
            let claims = prove(&mut p, &tables, n_b, n_l, n_q);
            let got = check(b"steering-pad", p.log(), (n_b, n_l, n_q)).expect("a padded instance verifies");
            assert_eq!(got.leaf.eval, claims.leaf.eval);
        }
    }

    /// A miswired path is caught: a selector bit flipped, the two halves
    /// swapped, the leaf moved to another query, and a changed child. A
    /// changed sibling is not: it sits in no constraint.
    #[test]
    fn miswired_paths_are_rejected() {
        let shape = PathShape { log_bits: DIMS.0, log_levels: DIMS.1, log_queries: DIMS.2 };
        let honest = || instance(&mut Xorshift(0x57EE_4147), DIMS, (4, 4), F128::ZERO);
        assert!(!rejected(&honest(), DIMS), "the honest instance verifies");

        let mut t = honest();
        t.sel[shape.slot(1, 2)] += F128::ONE;
        assert!(rejected(&t, DIMS), "a flipped selector bit");

        let mut t = honest();
        let pos = shape.digest(2, 1).start;
        (t.parent_left[pos], t.parent_right[pos]) = (t.parent_right[pos], t.parent_left[pos]);
        assert!(rejected(&t, DIMS), "swapped halves");

        let mut t = honest();
        t.leaf.swap(0, shape.leaf(1).start);
        assert!(rejected(&t, DIMS), "a leaf digest moved to another query");

        let mut t = honest();
        t.children[shape.digest(2, 3).start] += F128::ONE;
        assert!(rejected(&t, DIMS), "a changed child");

        let mut t = honest();
        let (d, q) = (1, 1);
        let unselected = if t.sel[shape.slot(d, q)] == F128::ONE { &mut t.parent_left } else { &mut t.parent_right };
        unselected[shape.digest(d, q).start] += F128::ONE;
        assert!(!rejected(&t, DIMS), "the sibling is the hash chain's to catch, not the steering's");
    }
}
