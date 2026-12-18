//! The query check: a child opening's query half — fold consistency
//! (`Enc(ū)[p]` against the folded column) and the top boundary (each
//! query's top path digest against the cap entry) — as one protocol over
//! tables a recursive verifier reads as virtual columns. The Merkle paths
//! are [`super::steering`]'s; the column fold is [`super::cols`].
//!
//! Entry points: [`prove`] (over [`Sinks`]) and [`run_query`] (over
//! [`Domain`]), at the shape [`QueryDims`]; both leave [`QueryClaims`]. The
//! query-axis rounds are [`AxisTail`] messages, eq-stripped by
//! [`morps_core::round::eq_round_wide`].
//!
//! The tables, the protocol and its claims are
//! (docs/additive-encode-mle.md §5); at arity `K` (docs/recursion.md §10.4).

use morps_core::channel::{Count, Prover, Shape, Sink, Verifier};
use morps_core::mle::{eq_points, eval_mle, fold_low, log2_ceil};
use morps_core::sym::{Arith, Domain, Sinks, Source};
use morps_core::{F128, VerifyError};
use morps_field::ZipEq;

use super::cols;
use super::msg::{Evals, OUTPUT};
use morps_core::channel::{ClaimedSum, Message, RoundPair, Tag, message};
use morps_core::mle::{EqSuffix, eq_table_in, fold_low_in_place};
use morps_core::sym::Claim;
use morps_field::eq_table;
use morps_sumcheck::linrows::Scalar;
use morps_sumcheck::sumcheck::{fold_low_and_pair_sums, pair_sums_low};

// -------------------------------------------------------------- dims

/// The query check's dimensions: shape, both sides hold them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryDims {
    /// `ν`, the row rounds: the fold's challenges, `α`.
    pub nu: usize,
    /// `n_r`, `log₂` of the row padded to a power of two.
    pub log_row_len: usize,
    /// `n_e`, `log₂` of the codeword: a position's bits.
    pub log_encode_len: usize,
    /// `log₂` of the padded query axis.
    pub log_queries: usize,
    /// The live queries, one a squeeze: the rest of the axis is padding.
    pub live_queries: usize,
    /// `log₂` of the field elements in one digest.
    pub log_elems: usize,
    /// The path's levels below the cap: the low bits of a position the
    /// cap ignores.
    pub path_levels: usize,
    /// `lg K`: the children checked at once (`docs/recursion.md`
    /// §10.4), side by side, the child the top coordinates of every table's
    /// query axis, and of the row's, the cap's and a position's. Zero at one
    /// child.
    pub lg_k: usize,
}

impl QueryDims {
    /// `log₂` of the cap's entries: the position bits above the path.
    pub fn cap_depth(&self) -> usize {
        self.log_encode_len - self.path_levels
    }

    /// `log₂` of the position bits' period on `PCS.Sel`: a position's bits
    /// (the child's among them, above the codeword's), padded to a power of
    /// two ([`Self::period_lg`]).
    pub fn log_period(&self) -> usize {
        Self::period_lg(self.log_encode_len, self.lg_k)
    }

    /// **The stacked engine's position axis**: over `2^lg_k` children side by
    /// side a position is read as `p ‖ c`, the child's bits above the
    /// codeword's `log_encode_len`, so the axis is `⌈log₂(log_encode_len +
    /// lg_k)⌉` bits wide (`docs/recursion.md` §10.4). A parent's `PCS.Sel`
    /// tile is laid on it, the child bits held as zeros.
    pub fn period_lg(log_encode_len: usize, lg_k: usize) -> usize {
        log2_ceil(log_encode_len + lg_k)
    }

    /// The children, `K`.
    pub fn children(&self) -> usize {
        1 << self.lg_k
    }

    /// The query-axis sumcheck's rounds: the query axis with the child's.
    pub fn axis_rounds(&self) -> usize {
        self.log_queries + self.lg_k
    }

    /// The query-axis round polynomial's degree with the eq factor stripped:
    /// one factor a row coordinate, and the child's eq over several children.
    pub fn axis_degree(&self) -> usize {
        self.log_row_len.max(self.cap_depth()) + usize::from(self.lg_k > 0)
    }

    /// The [`AxisTail`] messages a query-axis round sends.
    pub fn axis_messages(&self) -> usize {
        self.axis_degree().div_ceil(AxisTail::ARITY)
    }

    /// Refuse dimensions no opening has.
    ///
    /// # Errors
    ///
    /// If there is no row round, the row is shorter than four entries or not
    /// strictly inside the codeword, the live count is not in `1..=2^k`, the
    /// path is longer than a position, or the cap is deeper than the row.
    pub fn check(&self) -> Result<(), String> {
        let QueryDims { nu, log_row_len, log_encode_len, log_queries, live_queries, path_levels, .. } = *self;
        if nu == 0 {
            return Err("query check: no row rounds".into());
        }
        if log_row_len < 2 || log_row_len >= log_encode_len {
            return Err(format!("query check: a row of 2^{log_row_len} in a codeword of 2^{log_encode_len} is not a code"));
        }
        if live_queries == 0 || live_queries > 1usize << log_queries {
            return Err(format!("query check: {live_queries} live queries on a 2^{log_queries} axis"));
        }
        if path_levels == 0 || path_levels > log_encode_len {
            return Err(format!("query check: a path of {path_levels} levels over {log_encode_len} position bits"));
        }
        // The outer phase reads the cap's index off the row's low bits.
        if log_encode_len - path_levels > log_row_len {
            return Err(format!("query check: a cap of depth {} over a row of 2^{log_row_len}", log_encode_len - path_levels));
        }
        Ok(())
    }
}

// ------------------------------------------------------------- claims

/// Everything the query check leaves, each a claim on one table.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "the query check's claims: discharge them or hand them on"]
pub struct QueryClaims<V = F128> {
    /// `ũ` at `r ‖ c*`.
    pub row: Claim<V>,
    /// The packed cap at `τ_e ‖ r' ‖ c*`, `r'` the outer point's first
    /// `cap_depth` coordinates.
    pub cap: Claim<V>,
    /// The packed top digests at `τ_e ‖ α_q`.
    pub top: Claim<V>,
    /// The position bits at `β ‖ ρ`, bit `i` of query `q` at
    /// `i + 2^period·q`, over the codeword's bits.
    pub sel: Claim<V>,
    /// `Cols` at `r ‖ α_q ‖ c`, one per child.
    pub cols: Vec<Claim<V>>,
}

morps_core::map_val!(QueryClaims { nested row, nested cap, nested top, nested sel, nested cols });

// -------------------------------------------------------------- wire

message!(
    /// Five coefficients `q_j … q_{j+4}` of a query-axis round's eq-stripped
    /// polynomial: a round sends `⌈d/5⌉` of them, zero past its degree `d`
    /// ([`morps_core::channel::Sink::eq_rounds_wide`]).
    AxisTail, Tag::AxisTail, { a, b, c, d, e }
);

/// The outer phase: `var` round tails, then `(t̃, ũ)` and `(C̃ap, L̂cap↑)`.
const OUTER: Shape = Shape::new(&[(RoundPair::KIND, Count::Var), (Evals::KIND, Count::Fixed(2))]);
/// The query-axis rounds: `var` [`AxisTail`] messages, a challenge a round.
const AXIS: Shape = Shape::new(&[(AxisTail::KIND, Count::Var)]);
/// The landing: `var` scalars, the position bits' evaluations then the two
/// products' partial products.
const LANDING: Shape = Shape::new(&[(Scalar::KIND, Count::Var)]);

/// The position bits' claim: one scalar.
const SEL: Shape = Shape::new(&[(Scalar::KIND, Count::Fixed(1))]);

/// The partial products a product of `n` factors sends: all but the first
/// factor and the last product, which the terminal takes as a pair.
fn chain_len(n: usize) -> usize {
    n.saturating_sub(2)
}

impl QueryDims {
    /// The landing's scalars: `n_e` bits and the two chains' partial products.
    pub fn landing_len(&self) -> usize {
        self.log_encode_len + chain_len(self.log_row_len) + chain_len(self.cap_depth())
    }
}

// ------------------------------------------------------------ prover

/// One query check as the prover holds it: the tables of the module header.
#[derive(Clone, Copy)]
pub struct QueryInstance<'a> {
    /// The child's code.
    pub ntt: &'a morps_cart::AdditiveNtt,
    /// `n_e`: the codeword's `log₂`.
    pub log_encode_len: usize,
    /// Each child's `α`: the row rounds' challenges, LSB-first over the columns'
    /// row axis, `ν` per child, `K` children.
    pub alphas: &'a [&'a [F128]],
    /// `ū`, zero past its length, `2^n_r` entries a child: child `c`'s at
    /// `r + 2^n_r·c`.
    pub row: &'a [F128],
    /// The positions over the whole query axis, a child's after the previous
    /// child's (`q + 2^k·c`): the live ones in squeeze order, then position 0.
    pub positions: &'a [usize],
    /// The live query count, a child's.
    pub live_queries: usize,
    /// `Cols` at `x + 2^ν·(q + 2^k·c)`.
    pub cols: &'a [F128],
    /// The packed cap at `e + E·(j + 2^cap_depth·c)`.
    pub cap: &'a [F128],
    /// The packed top digests at `e + E·(q + 2^k·c)`, zero on the padding.
    pub top: &'a [F128],
    /// `log₂ E`.
    pub log_elems: usize,
    /// The path's levels below the cap.
    pub path_levels: usize,
}

impl QueryInstance<'_> {
    /// The instance's dimensions, read off its tables.
    pub fn dims(&self) -> QueryDims {
        let lg_k = self.alphas.len().trailing_zeros() as usize;
        let k = (self.positions.len().trailing_zeros() as usize).saturating_sub(lg_k);
        QueryDims {
            nu: (self.cols.len().trailing_zeros() as usize).saturating_sub(k + lg_k),
            log_row_len: (self.row.len().trailing_zeros() as usize).saturating_sub(lg_k),
            log_encode_len: self.log_encode_len,
            log_queries: k,
            live_queries: self.live_queries,
            log_elems: self.log_elems,
            path_levels: self.path_levels,
            lg_k,
        }
    }
}

/// `V(j) = Σ_e eq(τ_e, e)·cap[e + E·j]`: the cap folded over its element
/// coordinates.
fn fold_elems(table: &[F128], tau_e: &[F128]) -> Vec<F128> {
    tau_e.iter().fold(table.to_vec(), |v, &t| fold_low(&v, t))
}

/// The children's sums' phase: one [`ClaimedSum`] per child, before the
/// outer phase.
const SUMS: Shape = Shape::new(&[(ClaimedSum::KIND, Count::Var)]);

/// Accumulate `weight · ⊗_i (1, factors[i])` into `acc` (length
/// `2^factors.len()`), by subset doubling: a row of the code as its tensor.
/// The tensor is built in `scratch`.
fn accumulate_row_tensor_in(acc: &mut [F128], factors: &[F128], weight: F128, scratch: &mut Vec<F128>) {
    let n = factors.len();
    assert_eq!(acc.len(), 1usize << n);
    scratch.clear();
    scratch.resize(1usize << n, F128::ZERO);
    let tab = scratch.as_mut_slice();
    tab[0] = weight;
    for (i, &c) in factors.iter().enumerate() {
        let (lo, hi) = tab.split_at_mut(1usize << i);
        for (h, &l) in hi[..lo.len()].iter_mut().zip_eq(lo.iter()) {
            *h = l * c;
        }
    }
    for (a, t) in acc.iter_mut().zip_eq(tab.iter()) {
        *a += *t;
    }
}

/// `Σ_{q ∈ [live, 2^k)} eq(alpha_q, q)`, `k = |alpha_q|`: the eq mass of the
/// padded tail of the query axis. Splitting each `q ≥ live` at the highest
/// bit where it differs from `live` (a one in `q`, a zero in `live`, `q`
/// free below), with `R_i = Π_{j>i} eq(α_j, live_j)`:
///
/// ```text
/// tail = Σ_{i : live_i = 0} R_i·α_i  +  eq(alpha_q, live)
/// ```
///
/// `k − 1` multiplications. Requires `1 ≤ live < 2^k`.
fn tail_mass<R: Arith>(alpha_q: &[R], live: usize) -> R {
    let k = alpha_q.len();
    assert!(live >= 1 && live < 1usize << k, "the tail is a proper suffix of the query axis");
    let mut acc = R::zero();
    let mut run = R::one();
    for i in (0..k).rev() {
        let ra = if i + 1 == k { alpha_q[i].clone() } else { run.mul(&alpha_q[i]) };
        if (live >> i) & 1 == 0 {
            acc = acc.add(&ra);
            run = run.add(&ra);
        } else {
            run = ra;
        }
    }
    acc.add(&run)
}

/// The padded queries' share of the query-axis sum: each sits at position 0,
/// where the two products are `k_f` and `k_g`.
fn axis_tail<R: Arith>(k_f: &R, mu_kg: &R, alpha_q: &[R], alpha_c: &[R], c_star: &[R], live: usize) -> Option<R> {
    if live == 1usize << alpha_q.len() {
        return None;
    }
    let mass = tail_mass(alpha_q, live);
    let mass = if alpha_c.is_empty() { mass } else { mass.mul(&eq_points(alpha_c, c_star)) };
    Some(k_f.add(mu_kg).mul(&mass))
}

/// `Π f`, sending the partial products the terminal does not take; returns
/// the pair whose product it is.
fn send_chain<K: Sink>(s: &mut K, f: &[F128]) -> (F128, F128) {
    match f {
        [] => (F128::ONE, F128::ONE),
        [x] => (*x, F128::ONE),
        [first, mid @ .., last] => {
            let mut acc = *first;
            for &x in mid {
                acc *= x;
                s.message(Scalar::new([acc]));
            }
            (acc, *last)
        }
    }
}

/// [`send_chain`]'s reads: each partial product and its relation.
fn read_chain<S: Source>(src: &mut S, f: &[S::Val]) -> Result<(S::Val, S::Val), VerifyError> {
    Ok(match f {
        [] => (S::Val::one(), S::Val::one()),
        [x] => (x.clone(), S::Val::one()),
        [first, mid @ .., last] => {
            let mut acc = first.clone();
            for x in mid {
                let p = src.scalar::<Scalar>()?;
                src.emit(p.add(&acc.mul(x)));
                acc = p;
            }
            (acc, last.clone())
        }
    })
}

/// Prove the query check, in either mode (only the handle's sinks differ).
///
/// # Panics
///
/// If the tables do not have the module header's shapes.
pub fn prove<S: Sinks>(ch: &mut Prover<S>, inst: &QueryInstance<'_>) -> QueryClaims {
    let d = inst.dims();
    d.check().expect("the query check's dimensions");
    let (nu, n_r, n_e, k, live, lg_k) = (d.nu, d.log_row_len, d.log_encode_len, d.log_queries, d.live_queries, d.lg_k);
    let k_n = d.children();
    assert!(inst.row.len().is_power_of_two() && inst.positions.len().is_power_of_two(), "cubes");
    assert_eq!(inst.cols.len(), 1usize << (nu + k + lg_k), "Cols is x + 2^ν·(q + 2^k·c)");
    assert_eq!(inst.cap.len(), 1usize << (d.log_elems + d.cap_depth() + lg_k), "the cap is e + E·(j + 2^cd·c)");
    assert_eq!(inst.top.len(), 1usize << (d.log_elems + k + lg_k), "the top digests are e + E·(q + 2^k·c)");
    assert!(inst.positions.iter().all(|&p| p < 1usize << n_e), "a position past the codeword");
    let positions = || inst.positions.chunks_exact(1 << k);
    assert!(positions().all(|ps| ps[live..].iter().all(|&p| p == 0)), "padded queries sit at position 0");
    assert!(inst.alphas.iter().all(|a| a.len() == nu), "α is the row rounds'");
    let alpha_qc = ch.challenges(k + lg_k);
    let (alpha_q, alpha_c) = alpha_qc.split_at(k);
    let tau_e = ch.challenges(d.log_elems);

    // T.
    let top_point: Vec<F128> = tau_e.iter().chain(&alpha_qc).copied().collect();
    let top_eval = eval_mle(inst.top, &top_point);
    ch.run_phase(OUTPUT, 0, |s| s.message(ClaimedSum::new([top_eval])));

    // Each child's σ_c, and `t(r, c) = Σ_q w_{c,q}·E(p_{c,q}, r)`.
    let w = morps_sumcheck::hadamard::prefix_eq_table(alpha_q, live, 1 << alpha_q.len(), F128::ONE);
    let ec = eq_table(alpha_c);
    let wq = |c: usize, q: usize| w[q] * ec[c];
    let rows_n = 1usize << n_r;
    let bound = cols::BoundCols::new(inst.cols, inst.alphas, alpha_q);
    let sums = bound.sums();
    let mut t = vec![F128::ZERO; rows_n << lg_k];
    let mut scratch = Vec::with_capacity(rows_n);
    for ((c, ps), tc) in positions().enumerate().zip_eq(t.chunks_exact_mut(rows_n)) {
        for (q, &p) in ps[..live].iter().enumerate() {
            let factors = inst.ntt.row_factors(p as u64);
            accumulate_row_tensor_in(tc, &factors, wq(c, q), &mut scratch);
        }
    }
    let sigma = ec.iter().zip_eq(sums).fold(F128::ZERO, |a, (&e, &x)| a + e * x);
    morps_core::honest_assert_eq!(sigma, t.iter().zip_eq(inst.row).fold(F128::ZERO, |a, (&x, &y)| a + x * y), "the sums are the rows'");
    ch.run_phase(SUMS, k_n, |s| {
        for &x in sums {
            s.message(ClaimedSum::new([x]));
        }
    });

    // λ, then the outer phase with the cap joined: over `(x, c)`,
    // `ū·t + λ·V↑·L↑`, the cap's index the low `cap_depth` bits of `x`.
    let lambda = ch.challenge();
    let cap_v = fold_elems(inst.cap, &tau_e);
    let (pl, cd) = (d.path_levels, d.cap_depth());
    let mut v_up = Vec::with_capacity(rows_n << lg_k);
    for cap_c in cap_v.chunks_exact(1 << cd) {
        v_up.extend((0..rows_n).map(|x| lambda * cap_c[x & ((1 << cd) - 1)]));
    }
    let mut l_up = vec![F128::ZERO; rows_n << lg_k];
    for (c, ps) in positions().enumerate() {
        for (q, &p) in ps[..live].iter().enumerate() {
            l_up[(p >> pl) + (c << n_r)] += wq(c, q);
        }
    }
    let (c_rc, t_eval, row_eval, cap_eval, lcap_eval) = ch.run_phase(OUTER, n_r + lg_k, |s| {
        let (mut tv, mut rv, mut vv, mut lv) = (t, inst.row.to_vec(), v_up, l_up);
        let (challenges, last) = s.sum_rounds::<RoundPair>("query outer", n_r + lg_k, sigma + lambda * top_eval, |_, chal, _| {
            let (a, b) = match chal {
                None => (pair_sums_low(&tv, &rv), pair_sums_low(&vv, &lv)),
                Some(c) => (fold_low_and_pair_sums(&mut tv, &mut rv, c), fold_low_and_pair_sums(&mut vv, &mut lv, c)),
            };
            (RoundPair::new([a[0] + b[0], a[1] + b[1]]), None)
        });
        let chal = *challenges.last().expect("a row round");
        let at = |v: &[F128]| fold_low(v, chal)[0];
        let (t_eval, row_eval, vl_eval, lcap_eval) = (at(&tv), at(&rv), at(&vv), at(&lv));
        let c_rc = challenges.into_point_low_first();
        let cap_point: Vec<F128> = c_rc[..cd].iter().chain(&c_rc[n_r..]).copied().collect();
        let cap_eval = eval_mle(&cap_v, &cap_point);
        morps_core::honest_assert_eq!(vl_eval, lambda * cap_eval, "the cap's lift");
        morps_core::honest_assert_eq!(last, t_eval * row_eval + vl_eval * lcap_eval, "the outer terminal");
        s.message(Evals::new([t_eval, row_eval]));
        s.message(Evals::new([cap_eval, lcap_eval]));
        (c_rc, t_eval, row_eval, cap_eval, lcap_eval)
    });
    let (c_r, c_star) = c_rc.split_at(n_r);

    // μ, then the query-axis sumcheck of `Ec·(Π F_i + μ·P·Π G_b)`.
    let mu = ch.challenge();
    let mu_p = c_r[cd..].iter().fold(mu, |a, &x| a * (F128::ONE + x));
    let tables = inst.ntt.tables();
    let n_ax = k + lg_k;
    let f_at = |i: usize, p: usize| F128::ONE + c_r[i] * (F128::ONE + tables.w_hat(i, p as u64));
    // Every table over the query axis, folded together: the `F_i`, the
    // `G_b`, the position bits, and over several children `eq(c*, c)`.
    let bit = |p: usize, b: usize| if (p >> b) & 1 == 1 { F128::ONE } else { F128::ZERO };
    let over = |f: &dyn Fn(usize) -> F128| -> Vec<F128> { inst.positions.iter().map(|&p| f(p)).collect() };
    let es = eq_table(c_star);
    let mut tabs: Vec<Vec<F128>> = (0..n_r)
        .map(|i| over(&|p| f_at(i, p)))
        .chain((0..cd).map(|b| over(&|p| F128::ONE + c_r[b] + bit(p, pl + b))))
        .chain((0..n_e).map(|b| over(&|p| bit(p, b))))
        .chain((lg_k > 0).then(|| (0..1usize << n_ax).map(|x| es[x >> k]).collect()))
        .collect();
    let (f_at_tab, g_at_tab, s_at_tab) = (0..n_r, n_r..n_r + cd, n_r + cd..n_r + cd + n_e);
    let k_f = (0..n_r).fold(F128::ONE, |a, i| a * f_at(i, 0));
    let mu_kg = c_r[..cd].iter().fold(mu_p, |a, &x| a * (F128::ONE + x));
    let claim0 = t_eval + mu * lcap_eval + axis_tail(&k_f, &mu_kg, alpha_q, alpha_c, c_star, live).unwrap_or(F128::ZERO);
    let (deg, m) = (d.axis_degree(), d.axis_messages());
    let (rho, sigma_ax) = ch.run_phase(AXIS, n_ax * m, |s| {
        let mut eq = EqSuffix::new(alpha_qc.get(1..).unwrap_or(&[]));
        // `p ← p·(a + b·X)`, in place.
        let times = |p: &mut Vec<F128>, a: F128, b: F128| {
            p.push(F128::ZERO);
            for j in (1..p.len()).rev() {
                p[j] = p[j] * a + p[j - 1] * b;
            }
            p[0] *= a;
        };
        let (bound, sigma) = s.eq_rounds_wide::<AxisTail>("query axis", &alpha_qc, claim0, deg, |_, chal, _| {
            if let Some(c) = chal {
                eq.advance();
                tabs.iter_mut().for_each(|t| fold_low_in_place(t, c));
            }
            let mut acc = vec![F128::ZERO; deg + 1];
            for (j, &wj) in eq.table().iter().enumerate() {
                let line = |t: &[F128]| (t[2 * j], t[2 * j] + t[2 * j + 1]);
                let mut fp = vec![F128::ONE];
                for t in &tabs[f_at_tab.clone()] {
                    let (a, b) = line(t);
                    times(&mut fp, a, b);
                }
                let mut gp = vec![mu_p];
                for t in &tabs[g_at_tab.clone()] {
                    let (a, b) = line(t);
                    times(&mut gp, a, b);
                }
                for (x, &y) in fp[..gp.len()].iter_mut().zip_eq(&gp) {
                    *x += y;
                }
                if let Some(t) = tabs.get(s_at_tab.end) {
                    let (a, b) = line(t);
                    times(&mut fp, a, b);
                }
                for (x, &y) in acc.iter_mut().zip_eq(&fp) {
                    *x += wj * y;
                }
            }
            let q0 = acc.remove(0);
            (acc, Some(q0))
        });
        if let Some(&c) = bound.last() {
            tabs.iter_mut().for_each(|t| fold_low_in_place(t, c));
        }
        (bound.into_point_low_first(), sigma)
    });

    // The landing: the position bits at ρ, and the products' chains.
    let at = |r: std::ops::Range<usize>| -> Vec<F128> { tabs[r].iter().map(|t| t[0]).collect() };
    let (s_evals, f_evals, g_evals) = (at(s_at_tab.clone()), at(f_at_tab), at(g_at_tab));
    ch.run_phase(LANDING, d.landing_len(), |s| {
        for &x in &s_evals {
            s.message(Scalar::new([x]));
        }
        let (fa, fb) = send_chain(s, &f_evals);
        let (ga, gb) = send_chain(s, &g_evals);
        let e = tabs.get(s_at_tab.end).map_or(F128::ONE, |t| t[0]);
        morps_core::honest_assert_eq!(sigma_ax, e * (fa * fb + mu_p * ga * gb), "the query axis terminal");
    });
    // β, then the position bits' claim as one sent value.
    let beta = ch.challenges(d.log_period());
    let eb = eq_table(&beta);
    let sel_eval = s_evals.iter().zip_eq(&eb[..n_e]).fold(F128::ZERO, |a, (&s, &e)| a + s * e);
    ch.run_phase(SEL, 0, |s| s.message(Scalar::new([sel_eval])));

    // The column folds, each child's from its σ_c, at its own `α`.
    let cols_claims = cols::prove_children(ch, bound, inst.alphas, alpha_q);

    QueryClaims {
        row: Claim { point: c_rc.clone(), eval: row_eval },
        cap: Claim { point: tau_e.iter().chain(&c_r[..cd]).chain(c_star).copied().collect(), eval: cap_eval },
        top: Claim { point: top_point, eval: top_eval },
        sel: Claim { point: beta.into_iter().chain(rho).collect(), eval: sel_eval },
        cols: cols_claims,
    }
}

// ---------------------------------------------------------- verifier

/// The query check in any domain: [`prove`]'s walk, reading its messages off
/// the handle's stream, stating its relations and returning the claims.
/// `alphas` are each child's fold `α`, LSB-first, as the caller holds them.
/// The child's code is on the standard coset.
///
/// # Errors
///
/// If `dims` is no opening's, `alphas` are not its children's `ν` row
/// challenges, the wire is not the protocol's shape, or, at `Native`, a
/// relation fails.
pub fn run_query<D: Domain>(v: &mut Verifier<D>, dims: &QueryDims, alphas: &[&[D::Val]]) -> Result<QueryClaims<D::Val>, VerifyError> {
    dims.check()?;
    let (nu, n_r, n_e, k, live, pl, lg_k) = (dims.nu, dims.log_row_len, dims.log_encode_len, dims.log_queries, dims.live_queries, dims.path_levels, dims.lg_k);
    let cd = dims.cap_depth();
    if alphas.len() != dims.children() || alphas.iter().any(|a| a.len() != nu) {
        return Err(format!("query check: {} children's α for {} of {nu} row rounds", alphas.len(), dims.children()).into());
    }
    let alpha_qc = v.challenges(k + lg_k);
    let (alpha_q, alpha_c) = alpha_qc.split_at(k);
    let tau_e = v.challenges(dims.log_elems);
    let top = v.run_phase(OUTPUT, 0, |src| Ok(src.scalar::<ClaimedSum>()?))?;

    let k_n = dims.children();
    let sums = v.run_phase(SUMS, k_n, |src| (0..k_n).map(|_| Ok(src.scalar::<ClaimedSum>()?)).collect::<Result<Vec<_>, _>>())?;
    let (s0, rest) = sums.split_first().expect("a child");
    let sigma = rest
        .iter()
        .enumerate()
        .fold(s0.mul(&morps_core::mle::eq_at(alpha_c, 0)), |acc, (c, x)| acc.add(&x.mul(&morps_core::mle::eq_at(alpha_c, (c + 1) as u64))));
    let lambda = v.challenge();
    let start = sigma.add(&lambda.mul(&top));
    let outer = v.run_phase(OUTER, n_r + lg_k, |src| {
        let (bound, last) = src.sum_rounds::<RoundPair>("query outer", n_r + lg_k, start)?;
        let a = src.message::<Evals>()?;
        let b = src.message::<Evals>()?;
        src.emit(last.add(&a[0].mul(&a[1])).add(&lambda.mul(&b[0]).mul(&b[1])));
        Ok((bound.into_point_low_first(), a[0].clone(), a[1].clone(), b[0].clone(), b[1].clone()))
    });
    let (c_rc, t_eval, row_eval, cap_eval, lcap_eval) = outer.map_err(morps_core::error::at("query check"))?;
    let (c_r, c_star) = c_rc.split_at(n_r);

    let one = D::Val::one();
    let k = v.constants();
    let mu = v.challenge();
    let mu_p = c_r[cd..].iter().fold(mu.clone(), |a, x| a.mul(&one.add(x)));
    let tables = morps_ntt::basis::Tables::new(n_e, morps_ntt::basis::Domain::StandardCoset);
    let claim0 = {
        let base = t_eval.add(&mu.mul(&lcap_eval));
        if live == 1usize << alpha_q.len() {
            base
        } else {
            let k_f = morps_core::mle::product((0..n_r).map(|i| one.add(&c_r[i].mul(&k.constant(F128::ONE + tables.offset(i))))));
            let mu_kg = c_r[..cd].iter().fold(mu_p.clone(), |a, x| a.mul(&one.add(x)));
            base.add(&axis_tail(&k_f, &mu_kg, alpha_q, alpha_c, c_star, live).expect("a padded axis"))
        }
    };
    let (n_ax, deg, m) = (dims.axis_rounds(), dims.axis_degree(), dims.axis_messages());
    let (rho, sigma_ax) = v.run_phase(AXIS, n_ax * m, |src| {
        let (bound, sigma) = src.eq_rounds_wide::<AxisTail>("query axis", &alpha_qc, claim0, deg)?;
        Ok((bound.into_point_low_first(), sigma))
    })?;
    let rho_c = &rho[rho.len() - lg_k..];
    let s_evals = v.run_phase(LANDING, dims.landing_len(), |src| {
        let s = (0..n_e).map(|_| Ok(src.scalar::<Scalar>()?)).collect::<Result<Vec<_>, VerifyError>>()?;
        let f: Vec<D::Val> = (0..n_r)
            .map(|i| {
                let row = tables.row(i);
                let a = (i..n_e).fold(k.constant(F128::ONE + tables.offset(i)), |a, b| a.add(&s[b].mul(&k.constant(row[b - i]))));
                one.add(&c_r[i].mul(&a))
            })
            .collect();
        let g: Vec<D::Val> = (0..cd).map(|b| one.add(&c_r[b]).add(&s[pl + b])).collect();
        let (fa, fb) = read_chain(src, &f)?;
        let (ga, gb) = read_chain(src, &g)?;
        let term = fa.mul(&fb).add(&mu_p.mul(&ga).mul(&gb));
        let term = if lg_k == 0 { term } else { term.mul(&eq_points(c_star, rho_c)) };
        src.emit(sigma_ax.add(&term));
        Ok(s)
    })?;
    let beta = v.challenges(dims.log_period());
    let eb = eq_table_in(&beta);
    let sel_eval = v.run_phase(SEL, 0, |src| {
        let sel = src.scalar::<Scalar>()?;
        src.emit(s_evals.iter().zip_eq(&eb[..n_e]).fold(sel.clone(), |a, (s, e)| a.add(&s.mul(e))));
        Ok(sel)
    })?;

    let cols = cols::run_cols_children(v, &sums, alphas, alpha_q)?;

    Ok(QueryClaims {
        row: Claim { point: c_rc.clone(), eval: row_eval },
        cap: Claim { point: tau_e.iter().chain(&c_r[..cd]).chain(c_star).cloned().collect(), eval: cap_eval },
        top: Claim { point: tau_e.iter().chain(&alpha_qc).cloned().collect(), eval: top },
        sel: Claim { point: beta.into_iter().chain(rho).collect(), eval: sel_eval },
        cols,
    })
}
#[cfg(test)]
mod tests {
    use morps_core::audit::audit;
    use morps_core::sym::{Fixed, Native, Plain, assume_fixed};
    use morps_core::testing::Xorshift;
    use morps_core::trace::{Trace, Traced};
    use morps_core::wire::ProofReader;

    use super::*;
    use morps_ntt::AdditiveNttF128 as AdditiveNtt;

    /// Bit `i` of query `q` at `i + period·q`: the `PCS.Sel` layout.
    fn selectors_from_indices(indices: &[usize], period: usize) -> Vec<F128> {
        let mut sel = vec![F128::ZERO; indices.len() * period];
        for (q, &v) in indices.iter().enumerate() {
            for i in (0..period).filter(|i| (v >> i) & 1 == 1) {
                sel[i + period * q] = F128::ONE;
            }
        }
        sel
    }

    /// [`tail_mass`] against the brute-force sum at every live count of small
    /// axes.
    #[test]
    fn tail_mass_is_the_brute_force_sum() {
        let mut rng = Xorshift(0x7A11_0001);
        for k in 1..=5usize {
            let alpha: Vec<F128> = (0..k).map(|_| rng.f128()).collect();
            let w = eq_table(&alpha);
            for live in 1..1usize << k {
                assert_eq!(tail_mass(&alpha, live), w[live..].iter().fold(F128::ZERO, |a, &b| a + b), "k = {k}, live = {live}");
            }
        }
    }

    /// An honest instance at small dimensions for `K` children side by side: a
    /// random row, random positions with a repeat and a padded tail, columns
    /// satisfying fold consistency, a random cap and each live query's top digest
    /// its cap entry.
    struct Honest {
        /// The CART builtin for the instance's code (the file a level names).
        cart: morps_cart::AdditiveNtt,
        n_e: usize,
        /// Each child's `α`, LSB-first: the `ν` row rounds'.
        alpha: Vec<Vec<F128>>,
        row: Vec<F128>,
        positions: Vec<usize>,
        live: usize,
        cols: Vec<F128>,
        cap: Vec<F128>,
        top: Vec<F128>,
        pl: usize,
    }

    fn honest(seed: u64) -> Honest {
        honest_children(seed, 1)
    }

    fn honest_children(seed: u64, k_n: usize) -> Honest {
        let mut rng = Xorshift(seed);
        let (nu, n_r, n_e, k, live, pl) = (3usize, 3usize, 6usize, 3usize, 6usize, 4usize);
        let ntt = AdditiveNtt::standard_coset(n_e);
        let e = 2usize;
        let rows = 1usize << nu;
        let (mut alpha, mut row, mut positions, mut cols, mut cap, mut top) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..k_n {
            let a: Vec<F128> = (0..nu).map(|_| rng.f128()).collect();
            let r: Vec<F128> = (0..1usize << n_r).map(|_| rng.f128()).collect();
            let mut p: Vec<usize> = (0..1usize << k).map(|q| if q < live { rng.word() as usize % (1 << n_e) } else { 0 }).collect();
            p[3] = p[1];
            let mut enc = vec![F128::ZERO; 1 << n_e];
            enc[..r.len()].copy_from_slice(&r);
            ntt.forward_transform(&mut enc);
            // Each live column: random rows but the last, which is set so the
            // column folds to Enc(ū)[p].
            let wx = eq_table(&a);
            let mut cs = vec![F128::ZERO; rows << k];
            for q in 0..live {
                let col = &mut cs[q * rows..(q + 1) * rows];
                for c in col[..rows - 1].iter_mut() {
                    *c = rng.f128();
                }
                let partial = col[..rows - 1].iter().zip(&wx).fold(F128::ZERO, |acc, (&s, &w)| acc + s * w);
                col[rows - 1] = (enc[p[q]] + partial) * wx[rows - 1].invert().expect("nonzero");
            }
            let cp: Vec<F128> = (0..e << (n_e - pl)).map(|_| rng.f128()).collect();
            let mut tp = vec![F128::ZERO; e << k];
            for q in 0..live {
                for x in 0..e {
                    tp[x + e * q] = cp[x + e * (p[q] >> pl)];
                }
            }
            alpha.push(a);
            row.extend(r);
            positions.extend(p);
            cols.extend(cs);
            cap.extend(cp);
            top.extend(tp);
        }
        let cart = morps_cart::AdditiveNtt::new(n_r as u32, n_e as u32, morps_cart::NttDomain::StandardCoset.code()).expect("the test code");
        Honest { cart, n_e, alpha, row, positions, live, cols, cap, top, pl }
    }

    fn alphas(h: &Honest) -> Vec<&[F128]> {
        h.alpha.iter().map(Vec::as_slice).collect()
    }

    /// [`run_query`] at `Native` over the children's `α`, handed in (nothing
    /// here fixes them), its claims read out.
    fn native_query(v: &mut Verifier<Native>, dims: &QueryDims, a: &[&[F128]]) -> Result<QueryClaims, VerifyError> {
        let fixed: Vec<Vec<Fixed<F128>>> = a.iter().map(|x| x.iter().map(|&y| assume_fixed(y)).collect()).collect();
        let refs: Vec<&[Fixed<F128>]> = fixed.iter().map(Vec::as_slice).collect();
        Ok(morps_core::claim::MapVal::map(&run_query(v, dims, &refs)?, |x| **x))
    }

    fn inst<'a>(h: &'a Honest, alphas: &'a [&'a [F128]]) -> QueryInstance<'a> {
        QueryInstance {
            ntt: &h.cart,
            log_encode_len: h.n_e,
            alphas,
            row: &h.row,
            positions: &h.positions,
            live_queries: h.live,
            cols: &h.cols,
            cap: &h.cap,
            top: &h.top,
            log_elems: 1,
            path_levels: h.pl,
        }
    }

    /// Every claim the check leaves, against the tables it is about.
    fn all_true(h: &Honest, c: &QueryClaims) -> Result<(), &'static str> {
        let lg_k = h.alpha.len().trailing_zeros() as usize;
        let period = (h.n_e + lg_k).next_power_of_two();
        let cols_true = c.cols.iter().all(|cl| cl.eval == eval_mle(&h.cols, &cl.point));
        let checks = [
            (c.row.eval == eval_mle(&h.row, &c.row.point), "row"),
            (c.cap.eval == eval_mle(&h.cap, &c.cap.point), "cap"),
            (c.top.eval == eval_mle(&h.top, &c.top.point), "top"),
            (c.sel.eval == eval_mle(&selectors_from_indices(&h.positions, period), &c.sel.point), "sel"),
            (cols_true && c.cols.len() == h.alpha.len(), "cols"),
        ];
        checks.iter().find(|(ok, _)| !ok).map_or(Ok(()), |(_, what)| Err(*what))
    }

    /// Honest, native: the check verifies, both sides reach the same claims, and
    /// every claim is true of its table.
    #[test]
    fn an_honest_check_verifies_and_every_claim_is_true() {
        let h = honest(0x9E01);
        let a = alphas(&h);
        let mut p = Prover::new(b"query", Plain);
        let claims = prove(&mut p, &inst(&h, &a));
        let got = native_query(&mut Verifier::new(b"query", Native, ProofReader::new(p.log())), &inst(&h, &a).dims(), &a).expect("verifies");
        assert_eq!(got, claims, "both sides hold one set of claims");
        all_true(&h, &claims).expect("a claim is false");
    }

    /// Run the prover on edited tables and the verifier on the wire; refused if
    /// a relation fails or a claim is false of the honest tables.
    fn refused(h: &Honest, edit: impl FnOnce(&mut Honest)) -> bool {
        let mut lie = clone_honest(h);
        edit(&mut lie);
        let (a, la) = (alphas(h), alphas(&lie));
        let dims = inst(h, &a).dims();
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut p = Prover::new(b"query-lie", Plain);
            let _ = morps_core::honesty::dishonest(|| prove(&mut p, &inst(&lie, &la)));
            native_query(&mut Verifier::new(b"query-lie", Native, ProofReader::new(p.log())), &dims, &a)
        }));
        match run {
            Err(_) | Ok(Err(_)) => true,
            Ok(Ok(c)) => all_true(h, &c).is_err(),
        }
    }

    fn clone_honest(h: &Honest) -> Honest {
        Honest {
            cart: h.cart.clone(),
            n_e: h.n_e,
            alpha: h.alpha.clone(),
            row: h.row.clone(),
            positions: h.positions.clone(),
            live: h.live,
            cols: h.cols.clone(),
            cap: h.cap.clone(),
            top: h.top.clone(),
            pl: h.pl,
        }
    }

    /// Two children, one check (`docs/recursion.md` §10.4): the
    /// honest pair verifies with every claim true, and a lie in either child
    /// alone (a column symbol, an element of its `ū`, a position bit, its `α`, a
    /// top digest, a cap entry) is refused.
    #[test]
    fn two_children_are_checked_at_once() {
        let h = honest_children(0x9E21, 2);
        assert_ne!(h.alpha[0], h.alpha[1], "two distinct children");
        let a = alphas(&h);
        let mut p = Prover::new(b"query-two", Plain);
        let (claims, rec) = morps_core::testing::tamper::record(|| prove(&mut p, &inst(&h, &a)));
        let got = native_query(&mut Verifier::new(b"query-two", Native, ProofReader::new(p.log())), &inst(&h, &a).dims(), &a).expect("verifies");
        assert_eq!(got, claims, "both sides hold one set of claims");
        all_true(&h, &claims).expect("a claim is false");
        assert_eq!(claims.cols.len(), 2, "one Cols claim a child");
        assert_eq!(rec.locator().count(ClaimedSum::TAG), 1 + 2, "the top digest, then one sum a child");
        assert!(!refused(&h, |_| {}), "the honest pair");
        let (rows, row_n, cap_n, top_n, k) = (8usize, 8usize, 8usize, 16usize, 8usize);
        for c in 0..2 {
            assert!(refused(&h, |l| l.cols[c * rows * k + 1] += F128::ONE), "child {c}'s column symbol");
            assert!(refused(&h, |l| l.row[c * row_n + 2] += F128::ONE), "child {c}'s ū");
            assert!(refused(&h, |l| l.positions[c * k] ^= 1), "child {c}'s position bit");
            assert!(refused(&h, |l| *l.alpha[c].last_mut().expect("a row round") += F128::ONE), "child {c}'s α");
            assert!(refused(&h, |l| l.top[c * top_n + 2] += F128::ONE), "child {c}'s top digest");
            assert!(refused(&h, |l| l.cap[c * cap_n] += F128::ONE), "child {c}'s cap entry");
        }

        // Every element moved, the stream cut and extended, and a prover
        // lying at every message (`morps_core::testing::tamper`); the verdict
        // is the check and every claim it leaves, against the tables.
        use morps_core::testing::tamper::{Cells, Plan, lie_sweep, record, sweep};
        let dims = inst(&h, &a).dims();
        let run = || {
            let mut p = Prover::new(b"query-sweep", Plain);
            let _ = prove(&mut p, &inst(&h, &a));
            p.log().to_vec()
        };
        let verify = |b: &[u8]| -> Result<(), VerifyError> {
            let mut v = Verifier::new(b"query-sweep", Native, ProofReader::new(b));
            let c = native_query(&mut v, &dims, &a)?;
            v.finish()?;
            all_true(&h, &c).map_err(|what| VerifyError::Setup(format!("the {what} claim")))
        };
        let (log, rec) = record(run);
        sweep("query wire", &log, &Cells::sent(&rec, 0), Plan::Full, verify).assert_sound();
        lie_sweep("query lies", Plan::Full, &[], run, |b: &Vec<u8>| verify(b)).assert_sound();
    }

    /// **The children's sums along all-ones:** `σ = Σ_c eq(α_c, c)·σ_c` over the whole child cube reads this
    /// direction as a constant, so the outer sumcheck's claim moves by `δ`
    /// whatever `α_c` is. The per-child column folds bind each `σ_c`.
    #[test]
    fn the_childrens_sums_along_all_ones_are_refused() {
        use morps_core::testing::tamper::{lies, record, tag_name};
        let h = honest_children(0x9E21, 2);
        let a = alphas(&h);
        let run = || {
            let mut p = Prover::new(b"query-dir", Plain);
            let _ = prove(&mut p, &inst(&h, &a));
            p.log().to_vec()
        };
        let (_, rec) = record(run);
        // `top`, then one sum a child.
        let first_sum = rec.sent.iter().enumerate().filter(|(_, s)| tag_name(s.tag) == "ClaimedSum").nth(1).expect("the sums").0;
        let delta = F128::new(0xA5A5_0F0F_1234_5678, 0x0102_0304_0506_0708);
        let (bad, _) = lies(&[(first_sum, 0, delta), (first_sum + 1, 0, delta)], run);
        let dims = inst(&h, &a).dims();
        let mut v = Verifier::new(b"query-dir", Native, ProofReader::new(&bad));
        let verdict = native_query(&mut v, &dims, &a).and_then(|c| {
            v.finish()?;
            all_true(&h, &c).map_err(|what| VerifyError::Setup(format!("the {what} claim")))
        });
        eprintln!("children's sums along all-ones: {verdict:?}");
        assert_eq!(verdict.err(), Some(VerifyError::Reject { at: "query check", index: 0 }), "the sums along all-ones are accepted");
    }

    /// Every lie is refused: a column symbol, an element of `ū`, a position bit
    /// (low, and one the cap reads), a foreign `α`, a top digest that is not its
    /// cap entry, and a cap entry.
    #[test]
    fn every_lie_is_refused() {
        let h = honest(0x9E02);
        assert!(!refused(&h, |_| {}), "the honest tables");
        assert!(refused(&h, |l| l.cols[1] += F128::ONE), "a column symbol");
        assert!(refused(&h, |l| l.row[2] += F128::ONE), "an element of ū");
        assert!(refused(&h, |l| l.positions[0] ^= 1), "a low position bit");
        assert!(refused(&h, |l| l.positions[0] ^= 1 << (l.n_e - 1)), "a position bit the cap reads");
        // Round `i`'s message reads `α` above `i` only, so a prover's `α₀`
        // moves nothing it sends; its top coordinate moves every earlier
        // round's.
        assert!(refused(&h, |l| *l.alpha[0].last_mut().expect("a row round") += F128::ONE), "an α");
        assert!(refused(&h, |l| l.top[2] += F128::ONE), "a top digest");
        // A cap entry a live query reads.
        let hit = (h.positions[0] >> h.pl) * 2;
        assert!(refused(&h, |l| l.cap[hit] += F128::ONE), "a cap entry");

        // A top digest that is not its cap entry, with the prover telling
        // the truth about it.
        let mut bad = clone_honest(&h);
        bad.top[0] += F128::ONE;
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let ba = alphas(&bad);
            let mut p = Prover::new(b"query-top", Plain);
            let _ = morps_core::honesty::dishonest(|| prove(&mut p, &inst(&bad, &ba)));
            native_query(&mut Verifier::new(b"query-top", Native, ProofReader::new(p.log())), &inst(&bad, &ba).dims(), &ba)
                .map_or(true, |c| all_true(&bad, &c).is_err())
        }));
        assert!(run.unwrap_or(true), "a top digest off its cap entry verified");
    }

    /// Degree two in messages on a traced run, within the zk-IOP bounds, and
    /// the walk's cost at the fixed point's dimensions.
    #[test]
    fn the_traced_walk_is_degree_two_in_messages() {
        let h = honest(0x9E05);
        let ha = alphas(&h);
        let mut p = Prover::new(b"query-trace", Plain);
        let claims = prove(&mut p, &inst(&h, &ha));
        let mut t = Verifier::new(b"query-trace", Trace::new(), ProofReader::new(p.log()));
        let alpha: Vec<Fixed<Traced>> = h.alpha[0].iter().map(|&a| assume_fixed(t.domain_mut().input(a))).collect();
        let c = run_query(&mut t, &inst(&h, &ha).dims(), &[&alpha]).expect("records");
        assert_eq!(c.sel.eval.value(), claims.sel.eval);
        let dom = t.domain_mut();
        let outs: Vec<&Fixed<Traced>> = [&c.row.eval, &c.cap.eval, &c.top.eval, &c.sel.eval, &c.cols[0].eval].into();
        for o in outs {
            dom.output(o.get());
        }
        let a = audit(&t.into_domain().take_tape());
        a.hidden_degree_bounds().expect("the zk-IOP bounds");
        assert!(a.worst().msg <= 2, "degree {} in messages", a.worst().msg);
        eprintln!("query walk: {} muls, {} linear, {} log bytes", a.muls, a.lins, p.log().len());
    }
}
