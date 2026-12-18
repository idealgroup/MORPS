//! **The Hadamard sumcheck**: a child verifier's constraints and its ties
//! as one weighted sumcheck over its rows, `Σ_j μ(j)·v_j` with
//! `v_j = (A_j·z)·(B_j·z) + C_j·z` (`docs/recursion.md` §3.4 is the spec:
//! the weight, the rounds, the landing and the soundness argument;
//! `docs/zk-pads.md` §12.2 for a padded child, whose opening contracts
//! nothing in its parent).
//!
//! The run is `ν` degree-3 rounds over the rows (`(c₀, c₂, c₃)`,
//! [`GateRound`]), landing on `A(r)`, `B(r)`, `C(r)` and the weight, with
//! stripped riders beside it ([`Stripped`]: the child's vector MLEs). The
//! landing sends `P = A(r)·B(r)` beside the views, so that every relation
//! is of degree two in the sent values ([`landing_relations_direct`]).
//! This module is the arithmetic both sides share — the prover's tables
//! and rounds ([`Prover`]), the verifier's closed form ([`prefix_eq`]) and
//! relations — and sends nothing: its caller frames the rounds.

use morps_core::F128;
use morps_core::message;
use morps_core::sym::Arith;
use morps_field::ZipEq;
use morps_field::kernels::Acc256;

message!(
    /// One round of the Hadamard sumcheck over the rows: `(c₀, c₂, c₃)`
    /// of a degree-3 round polynomial, `c₁` recovered from the running
    /// claim ([`morps_core::round::sum_round`]).
    GateRound, morps_core::channel::Tag::GateRound, { c0, c2, c3 }
);

/// **`Σ_{j<n} eq(τ, j)·eq(r, j)`**, `τ` and `r` LSB-first over the same
/// `ν` coordinates: the constrained rows' part of the landing weight.
///
/// Per coordinate `eq(τ_b, j_b)·eq(r_b, j_b)` is `f_b(0) = (1+τ_b)(1+r_b)`
/// or `f_b(1) = τ_b·r_b`, so the sum over a prefix is a walk down `n`'s
/// bits: at a set bit, the rows below it with that bit clear add the
/// product so far times `f_b(0)` times the full sums `S = f(0) + f(1)` of
/// the bits beneath. In characteristic two `f_b(0) = 1 + τ_b + r_b + f_b(1)`
/// and `S_b = 1 + τ_b + r_b`: `f_b` costs one product and `S_b` none.
/// About `3ν` products; `n ≥ 2^ν` is the full product.
///
/// # Panics
///
/// If `τ` and `r` differ in length.
pub fn prefix_eq<V: Arith>(tau: &[V], r: &[V], n: u64) -> V {
    assert_eq!(tau.len(), r.len(), "hadamard: τ and r over different cubes");
    let nu = tau.len();
    let f: Vec<[V; 2]> = tau
        .iter()
        .zip_eq(r)
        .map(|(t, x)| {
            let tx = t.mul(x);
            [V::one().add(t).add(x).add(&tx), tx]
        })
        .collect();
    // `below[b] = Π_{b' < b} S_{b'}`, `S_b = 1 + τ_b + r_b`.
    let mut below = Vec::with_capacity(nu + 1);
    below.push(V::one());
    for (t, x) in tau.iter().zip_eq(r) {
        let s = V::one().add(t).add(x);
        let last = below.last().expect("seeded").clone();
        below.push(last.mul(&s));
    }
    morps_core::mle::prefix_sum(&f, &below, n)
}

/// **The constrained rows' eq table**: `eq(τ, j)` for `j < n_c`, zero past
/// them, over `2^ν` rows stored to the first `len`, `τ` LSB-first — the
/// first part of `μ`. The rows below `n_c` have every bit from
/// `L = ⌈lg n_c⌉` up clear, so their table is the low `L` coordinates'
/// scaled by the rest's `Π (1 + τ_k)`: `2^L` products, not `2^ν`.
pub fn prefix_eq_table(tau: &[F128], n_c: usize, len: usize, scale: F128) -> Vec<F128> {
    let l = morps_core::mle::log2_ceil(n_c).min(tau.len());
    let mut t = morps_field::eq_table_scaled(&tau[..l], scale * morps_core::mle::eq_at(&tau[l..], 0));
    t.truncate(n_c);
    t.resize(len, F128::ZERO);
    t
}

/// **The landing's two relations**, each zero on an honest run, the rows
/// stacked over `K` children with the child their low coordinates
/// ([`Prover`], `docs/recursion.md` §10.3), landed at `(r, r_c)`:
///
/// ```text
/// P + A·B
/// σ + eq(τ_c, r_c)·(prefix + ω_M)·(P + C)
/// ```
///
/// `σ` the last round's claim, `prefix` [`prefix_eq`] over the row bits,
/// `τ_c` the zerocheck's child coordinates, `A, B, C` the stacked views at
/// `(r, r_c)`, `P` their sent product and `ω_M` the ties' contraction, the
/// children's one system's. At one child there is no child coordinate and
/// `eq(τ_c, r_c) = 1`.
pub fn landing_relations_direct<V: Arith>(sigma: &V, (tau_c, r_c): (&[V], &[V]), prefix: &V, ties: &V, [a, b, c, p]: [&V; 4]) -> [V; 2] {
    let at_c = morps_core::mle::eq_points(tau_c, r_c);
    [p.add(&a.mul(b)), sigma.add(&at_c.mul(&prefix.add(ties)).mul(&p.add(c)))]
}

/// **The landing `[r, r_c]`**, each LSB-first, from the run's challenges
/// `at` in binding order: the rounds bind the top variable first
/// ([`Prover::bind`]), so the `nu` row bits come first and the child's,
/// the low ones ([`Prover`]), last.
pub fn landing<V: Clone>(at: &[V], nu: usize) -> [Vec<V>; 2] {
    let (r, r_c) = at.split_at(nu);
    [r, r_c].map(|b| b.iter().rev().cloned().collect())
}

/// The prover's tables: the three views and the weight over the rows.
///
/// Over `K` children (`docs/recursion.md` §10.3) the rows are the children's
/// stacked, the child the low `lg K` coordinates of the row index (row
/// `(j, c)` at `(j << lg K) | c`), so the rounds bind every child's row bits
/// first and the child last. The prover holds the stack as its parts
/// (`Tables`): through the row rounds each child's views over its own
/// rows and `μ` as its two factors ([`Mu`]), whose child factor is constant
/// there, so a round's sums are each child's at `μ`'s row factor, weighted
/// by its child factor; once the row bits are bound, the `K` children's
/// landed rows and `μ` over them. The row tables are stored to a prefix of
/// the rows, zero past it ([`morps_core::kernels::round_sums`]). Over
/// children of unequal systems the children are in groups, a system and a
/// row factor each, the group the top child coordinate
/// (`docs/stacked-groups.md` §1, [`Prover::stacked`]). When the first
/// group's rows above the top row bit are the same in every one of its
/// children (an application's), they are held once through the first
/// round (`docs/business-logic.md` §5.4).
#[derive(Clone, Debug)]
pub struct Prover {
    tables: Tables,
    /// The round's sums, when the bind that opened it computed them in its
    /// pass ([`morps_core::kernels::round_pass`]).
    next: Option<[F128; 3]>,
}

/// [`Prover`]'s tables, by the coordinates left to bind.
#[derive(Clone, Debug)]
enum Tables {
    /// Every row bit is left and the high half of the first group's rows
    /// is every one of its children's: that group's children's `[A, B, C]`
    /// and `μ`'s row factor over the low half, `hi` and `mu_hi` over the
    /// high half, all stored to one prefix of a half; every other group's
    /// as in [`Self::Rows`]. The first bind leaves [`Self::Rows`].
    Halves { n: usize, groups: Vec<Group>, hi: [Vec<F128>; 3], mu_hi: Vec<F128> },
    /// Row bits are left: a group's children's `[A, B, C]` over the `n`
    /// rows and `μ` as its factors over them, each group's row tables
    /// stored to one prefix.
    Rows { n: usize, groups: Vec<Group> },
    /// Only child bits are left: `[A, B, C]` and `μ` over the children,
    /// the row bits bound.
    Children { views: [Vec<F128>; 3], w: Vec<F128> },
}

/// `μ` over the stacked rows as its two factors: `μ(j, c) =
/// children[c]·rows[j]`, row `(j, c)` at `(j << lg K) | c`.
#[derive(Clone, Debug)]
pub struct Mu {
    /// The table over a child's rows: the constrained rows' eq prefix and
    /// the ties.
    pub rows: Vec<F128>,
    /// Each child's weight, `K` of them; `[1]` at one child.
    pub children: Vec<F128>,
}

/// **The children of one system** in [`Tables::Rows`]: their views and
/// `μ`'s factors.
#[derive(Clone, Debug)]
struct Group {
    views: Vec<[Vec<F128>; 3]>,
    mu: Mu,
}

impl Group {
    fn sum(&self) -> F128 {
        self.mu.children.iter().zip_eq(&self.views).fold(F128::ZERO, |s, (x, v)| s + *x * dot(&self.mu.rows, v))
    }
}

/// The child slots of a group: the most children any group has.
fn slots(groups: &[Group]) -> usize {
    groups.iter().map(|g| g.views.len()).max().expect("a group")
}

/// `Σ_j w(j)·(A_j·B_j + C_j)`.
fn dot(w: &[F128], [a, b, c]: &[Vec<F128>; 3]) -> F128 {
    w.iter().zip_eq(a).zip_eq(b).zip_eq(c).fold(F128::ZERO, |s, (((w, a), b), c)| s + *w * (*a * *b + *c))
}

/// `Σ_c children[c]·sums_c`: the row round's sums from each child's.
fn weigh(children: &[F128], sums: impl Iterator<Item = [F128; 3]>) -> [F128; 3] {
    children.iter().zip_eq_lazy(sums).fold([F128::ZERO; 3], |s, (x, g)| {
        let g = if *x == F128::ONE { g } else { g.map(|v| *x * v) };
        std::array::from_fn(|d| s[d] + g[d])
    })
}

/// A group's round sums over `n` rows ([`Tables::Rows`]).
fn row_sums(n: usize, g: &Group) -> [F128; 3] {
    let w = RowTerms(&g.mu.rows, n / 2);
    weigh(&g.mu.children, g.views.iter().map(|[a, b, c]| morps_core::kernels::round_sums(n, [a.as_slice(), b, c], &w)))
}

/// The groups' round sums added.
fn sum3(sums: impl Iterator<Item = [F128; 3]>) -> [F128; 3] {
    sums.fold([F128::ZERO; 3], |s, g| std::array::from_fn(|d| s[d] + g[d]))
}

/// Row `j` of `[A, B, C]` stored to a prefix: zero past it.
fn row(t: &[Vec<F128>; 3], j: usize) -> [F128; 3] {
    t.each_ref().map(|v| v.get(j).copied().unwrap_or(F128::ZERO))
}

impl Prover {
    /// **The run over a child whose opening contracts nothing in its parent**
    /// (`docs/zk-pads.md` §12.2): each child's views `[A, B, C]` over its
    /// `n = 2^ν` rows and `μ` as its factors (`K = mu.children.len()`
    /// children, one view table set each), the row tables stored to one
    /// prefix of at least a row, zero past it. The claimed sum is zero on an
    /// honest run.
    pub fn direct(n: usize, views: Vec<[Vec<F128>; 3]>, mu: Mu) -> Self {
        Self::stacked(n, vec![(views, mu)], None)
    }

    /// **[`Self::direct`] over groups of children of unequal systems**
    /// (`docs/stacked-groups.md` §2): each group's children's views and
    /// `μ`'s factors, the row tables stored to the group's own prefix of
    /// the `n` rows. Child `c` of group `g` is stacked child `c + g·k`, `k`
    /// the most children a group has; a group's slots past its children
    /// and the groups past `G` up to a power of two are zero.
    ///
    /// With `hi = (views, mu_hi)` the first group's views and `mu.rows`
    /// are over the low `n / 2` rows, stored to a prefix of that half, and
    /// `hi`'s over the high `n / 2`, the same in each of its children: the
    /// run over each child's `lo ‖ hi` (`docs/business-logic.md` §5.4).
    pub fn stacked(n: usize, groups: Vec<(Vec<[Vec<F128>; 3]>, Mu)>, hi: Option<([Vec<F128>; 3], Vec<F128>)>) -> Self {
        let groups: Vec<Group> = groups
            .into_iter()
            .map(|(views, mu)| {
                let (len, k) = (mu.rows.len(), mu.children.len());
                assert!(n.is_power_of_two() && (1..=n).contains(&len), "hadamard: the rows are not a cube's prefix");
                assert!(k.is_power_of_two(), "hadamard: the children are not a power of two");
                assert_eq!(views.len(), k, "hadamard: a view table set a child");
                assert!(views.iter().flatten().all(|t| t.len() == len), "hadamard: the tables are not one length");
                Group { views, mu }
            })
            .collect();
        assert!(!groups.is_empty(), "hadamard: a group");
        let tables = match hi {
            None => Tables::Rows { n, groups },
            Some((hi, mu_hi)) => {
                let len = groups[0].mu.rows.len();
                assert!(len <= n / 2, "hadamard: the rows are not a half's prefix");
                assert!(hi.iter().chain([&mu_hi]).all(|t| t.len() == len), "hadamard: the tables are not one length");
                Tables::Halves { n, groups, hi, mu_hi }
            }
        };
        let mut p = Self { tables, next: None };
        p.settle();
        p
    }

    /// Stacked child `child`'s views, if it is one ([`Self::stacked`]).
    fn views_of(&self, child: usize) -> Option<&[Vec<F128>; 3]> {
        match &self.tables {
            Tables::Halves { groups, .. } | Tables::Rows { groups, .. } => {
                let k = slots(groups);
                groups.get(child / k).and_then(|g| g.views.get(child % k))
            }
            Tables::Children { .. } => None,
        }
    }

    /// Once the row bits are bound, the children's landed rows stacked and
    /// `μ` over them, `children[c]·rows(r)`, zero at the empty slots.
    fn settle(&mut self) {
        let Tables::Rows { n, groups } = &self.tables else { return };
        if *n > 1 {
            return;
        }
        let (k, total) = (slots(groups), slots(groups) * groups.len().next_power_of_two());
        let stack = |f: &dyn Fn(&Group, usize) -> F128| {
            let mut t = vec![F128::ZERO; total];
            for (g, grp) in groups.iter().enumerate() {
                (0..grp.views.len()).for_each(|c| t[g * k + c] = f(grp, c));
            }
            t
        };
        let views = [0, 1, 2].map(|i| stack(&|grp, c| grp.views[c][i].first().copied().unwrap_or(F128::ZERO)));
        let w = stack(&|grp, c| grp.mu.children[c] * grp.mu.rows[0]);
        self.tables = Tables::Children { views, w };
    }

    /// `Σ_j w(j)·v_j` over the current tables: the claim the next round's
    /// sum rule recovers from.
    pub fn weighted_sum(&self) -> F128 {
        match &self.tables {
            Tables::Halves { groups, hi, mu_hi, .. } => {
                let (g0, high) = (&groups[0], dot(mu_hi, hi));
                let own = g0.mu.children.iter().zip_eq(&g0.views).fold(F128::ZERO, |s, (x, v)| s + *x * (dot(&g0.mu.rows, v) + high));
                groups[1..].iter().fold(own, |s, g| s + g.sum())
            }
            Tables::Rows { groups, .. } => groups.iter().fold(F128::ZERO, |s, g| s + g.sum()),
            Tables::Children { views, w } => dot(w, views),
        }
    }

    /// **Stripped riders' rounds** (`docs/zk-pads.md` §11.1 as built): per
    /// rider the coefficients `[c₀, c₁, c₂]` of `g(X) = Σ_j w_low(j)·v(X, j)`,
    /// `v = A·B + C` over the top remaining variable `X`, `w_low` the
    /// rider's weight over the variables below it ([`Stripped`]), read on
    /// its support alone. The weight's own factor in `X` is stripped: the
    /// verifier applies it ([`stripped_step`]). A pair's `v₀ = A₀·B₀ + C₀`,
    /// `v₁ = A₁·B₁ + A₀·B₀ + d_A·d_B + d_C` (Karatsuba, as a round's terms)
    /// and `d_A·d_B` are three reduced products, each accumulated against
    /// the weight unreduced.
    ///
    /// # Panics
    ///
    /// If no round is left.
    pub fn stripped_many(&self, riders: &[&Stripped]) -> Vec<[F128; 3]> {
        riders.iter().map(|wt| self.stripped(wt)).collect()
    }

    /// [`Self::stripped_many`] of one rider.
    fn stripped(&self, wt: &Stripped) -> [F128; 3] {
        let one = [F128::ONE];
        let none: [Vec<F128>; 3] = Default::default();
        // The low and high rows' tables, and the high rows' first index.
        type Rows<'a> = &'a [Vec<F128>; 3];
        let ((t, th, h), (lo, w)): ((Rows<'_>, Rows<'_>, usize), (usize, &[F128])) = match &self.tables {
            Tables::Halves { n, groups, hi, .. } if wt.child < groups[0].views.len() => ((&groups[0].views[wt.child], hi, 0), wt.below(n / 2)),
            Tables::Halves { n, .. } | Tables::Rows { n, .. } => {
                let v = self.views_of(wt.child).unwrap_or(&none);
                ((v, v, n / 2), wt.below(n / 2))
            }
            Tables::Children { views, .. } => ((views, views, views[0].len() / 2), (wt.child & (views[0].len() / 2).wrapping_sub(1), &one)),
        };
        assert!(matches!(self.tables, Tables::Halves { .. }) || h > 0, "hadamard: no round left to run");
        morps_core::kernels::par_ranges(w.len(), |r| {
            let mut acc = [Acc256::zero(); 3];
            for i in r {
                let x = w[i];
                if x.is_zero() {
                    continue;
                }
                let ([a0, b0, c0], [a1, b1, c1]) = (row(t, lo + i), row(th, h + lo + i));
                let (p0, dd) = (a0 * b0, (a0 + a1) * (b0 + b1));
                acc.iter_mut().zip_eq([p0 + c0, a1 * b1 + p0 + dd + c0 + c1, dd]).for_each(|(a, v)| a.mac(x, v));
            }
            acc.map(Acc256::reduce)
        })
    }

    /// **A stripped rider's claim before any round**: `Σ_e eq(point, e)·v`
    /// over its block of its child's rows (a debug check's).
    ///
    /// # Panics
    ///
    /// If a round has bound a row bit.
    pub fn stripped_sum(&self, wt: &Stripped) -> F128 {
        let (Tables::Rows { n, .. } | Tables::Halves { n, .. }) = &self.tables else { panic!("hadamard: the rows are bound") };
        assert_eq!(*n, 1 << wt.top, "hadamard: a stripped claim is over the unbound rows");
        let none: [Vec<F128>; 3] = Default::default();
        let v = self.views_of(wt.child).unwrap_or(&none);
        let w = wt.tables.last().expect("the full table");
        w.iter().enumerate().fold(F128::ZERO, |s, (e, x)| {
            let [a, b, c] = row(v, wt.base + e);
            s + *x * (a * b + c)
        })
    }

    /// One round's `(c₀, c₂, c₃)` of `Σ_j w(X, j)·(A(X, j)·B(X, j) + C(X, j))`
    /// over the top remaining variable, cut into tasks
    /// ([`morps_core::kernels::round_sums`]): through the row rounds each
    /// child's at `μ`'s row factor, weighted by its child factor.
    pub fn round(&self) -> [F128; 3] {
        if let Some(g) = self.next {
            return g;
        }
        match &self.tables {
            Tables::Halves { n, groups, hi: [ha, hb, hc], mu_hi } => {
                let (g0, rest) = groups.split_first().expect("a group");
                let mu = &g0.mu;
                let own = weigh(
                    &mu.children,
                    g0.views.iter().map(|[a, b, c]| {
                        morps_core::kernels::par_ranges(a.len(), |r| {
                            let mut acc = [Acc256::zero(); 3];
                            morps_core::kernels::Summand::add(
                                &RoundTerms,
                                r.start,
                                [&mu.rows, a, b, c].map(|t| &t[r.clone()]),
                                [mu_hi, ha, hb, hc].map(|t| &t[r.clone()]),
                                &mut acc,
                            );
                            acc.map(Acc256::reduce)
                        })
                    }),
                );
                sum3(std::iter::once(own).chain(rest.iter().map(|g| row_sums(*n, g))))
            }
            Tables::Rows { n, groups } => sum3(groups.iter().map(|g| row_sums(*n, g))),
            Tables::Children { views: [a, b, c], w } => {
                assert!(w.len() > 1, "hadamard: no round left to run");
                morps_core::kernels::round_sums(w.len(), [w.as_slice(), a, b, c], &RoundTerms)
            }
        }
    }

    /// Bind the top remaining variable to `r`, and when a round is left
    /// after it over the same tables, compute that round's sums in the same
    /// pass ([`morps_core::kernels::round_pass`]), which [`Self::round`]
    /// then returns: through the row rounds `μ`'s row factor is bound
    /// first, and each child's views then in one pass with their sums.
    pub fn bind(&mut self, r: F128) {
        let (sums, left) = match &mut self.tables {
            Tables::Halves { n, groups, hi, mu_hi } => {
                let g0 = &mut groups[0];
                morps_field::kernels::fold_halves(&mut g0.mu.rows, mu_hi, r);
                for t in &mut g0.views {
                    t.iter_mut().zip_eq(hi.iter()).for_each(|(l, h)| morps_field::kernels::fold_halves(l, h, r));
                }
                // The other groups' rows are below the high half: a bind alone.
                for Group { views, mu } in &mut groups[1..] {
                    morps_core::kernels::round_pass(*n, [&mut mu.rows], r, &());
                    views.iter_mut().for_each(|[a, b, c]| _ = morps_core::kernels::round_pass(*n, [a, b, c], r, &()));
                }
                self.tables = Tables::Rows { n: *n / 2, groups: std::mem::take(groups) };
                self.next = None;
                return self.settle();
            }
            Tables::Rows { n, groups } => {
                let sums = sum3(groups.iter_mut().map(|Group { views, mu }| {
                    morps_core::kernels::round_pass(*n, [&mut mu.rows], r, &());
                    let w = RowTerms(&mu.rows, *n / 4);
                    weigh(&mu.children, views.iter_mut().map(|[a, b, c]| morps_core::kernels::round_pass(*n, [a, b, c], r, &w)))
                }));
                *n /= 2;
                (sums, *n)
            }
            Tables::Children { views: [a, b, c], w } => (morps_core::kernels::round_pass(w.len(), [w, a, b, c], r, &RoundTerms), w.len()),
        };
        self.next = (left > 1).then_some(sums);
        self.settle();
    }

    /// The views and the weight at the landing, once every variable is bound:
    /// `(A(r), B(r), C(r), μ(r))`.
    pub fn landed(&self) -> [F128; 4] {
        let Tables::Children { views, w } = &self.tables else { panic!("hadamard: the run has not landed") };
        assert_eq!(w.len(), 1, "hadamard: the run has not landed");
        [views[0][0], views[1][0], views[2][0], w[0]]
    }
}

/// **A stripped rider's weight** (`docs/zk-pads.md` §11.1 as built): over
/// the stacked row index ([`Prover`]), the indicator of child `child` on
/// the child bits, `eq(point, ·)` on a block's `L` bits — rows `base ..
/// base + 2^L` of the child's rows — and the indicator of `base`'s bits
/// above them: zero off the block. The rounds bind the top coordinate
/// first, so a round weighs the coordinates below it; held by its
/// support, the block's eq tables over each prefix of its point
/// (`T_i = ⊗_{u<i} (1 + p_u, p_u)`, `i ≤ L`), not as tables over the rows.
#[derive(Clone, Debug)]
pub struct Stripped {
    child: usize,
    base: usize,
    /// `log₂` of the child's rows: the row bits.
    top: usize,
    /// `T_0, …, T_L`.
    tables: Vec<Vec<F128>>,
}

impl Stripped {
    /// The weight on child `child`'s rows `base .. base + 2^L` of `2^top`,
    /// `L = point.len()`, at `point` (LSB-first): `T_{i+1}` from `T_i` by
    /// doubling ([`morps_field::kernels::eq_double`]), one product an entry.
    ///
    /// # Panics
    ///
    /// If the block is not aligned inside the rows.
    pub fn block(child: usize, base: usize, top: usize, point: &[F128]) -> Self {
        let l = point.len();
        assert!(l <= top && base.is_multiple_of(1 << l) && base < 1 << top, "hadamard: a stripped block is aligned in the rows");
        let mut tables: Vec<Vec<F128>> = Vec::with_capacity(l + 1);
        tables.push(vec![F128::ONE]);
        for &p in point {
            let t = tables.last().expect("seeded");
            let mut next = vec![F128::ZERO; 2 * t.len()];
            let (lo, hi) = next.split_at_mut(t.len());
            lo.copy_from_slice(t);
            morps_field::kernels::eq_double(p, lo, hi);
            tables.push(next);
        }
        Self { child, base, top, tables }
    }

    /// The weight over a child's rows below a row round's top bit, `h` of
    /// them: its first nonzero row and its values from there.
    fn below(&self, h: usize) -> (usize, &[F128]) {
        let l = self.tables.len() - 1;
        if h >> l == 0 { (0, &self.tables[h.trailing_zeros() as usize]) } else { (self.base & (h - 1), &self.tables[l]) }
    }
}

/// **A stripped rider's step, the verifier's** (`docs/zk-pads.md` §11.1 as
/// built): the round's `g` sent as `(c₁, c₂)`, `c₀` recovered from the
/// running claim `σ = f(0)·g(0) + f(1)·g(1)` at the coordinate's factor
/// `f = (1 + β, β)` — `c₀ = σ + β·(c₁ + c₂)`, one product with the zeroizer
/// — and the next claim `g(r)`. At the last coordinate the claim is the
/// rows' `A·B + C` at the landing.
pub fn stripped_step<V: Arith>(sigma: &V, beta: &V, c: &[V], r: &V) -> V {
    let (c1, c2) = (&c[0], &c[1]);
    let c0 = sigma.add(&beta.mul(&c1.add(c2)));
    c0.add(&r.mul(&c1.add(&r.mul(c2))))
}

/// A round's terms over the tables `[w, A, B, C]`, per pair `(lo, hi)` with
/// `d = lo + hi`: `v(X) = A(X)·B(X) + C(X) = v₀ + v₁X + (d_A·d_B)X²` and
///
/// ```text
/// c₀ += w₀·v₀,   c₂ += w₀·d_A·d_B + d_w·v₁,   c₃ += d_w·d_A·d_B,
/// ```
///
/// with `v₁ = A₀·d_B + d_A·B₀ + d_C = A₁·B₁ + A₀·B₀ + d_A·d_B + d_C`
/// (Karatsuba): three reduced products a pair, the four products by `w`
/// accumulated unreduced.
struct RoundTerms;

impl morps_core::kernels::Summand<4, 3> for RoundTerms {
    #[inline]
    fn add(&self, _: usize, lo: [&[F128]; 4], hi: [&[F128]; 4], acc: &mut [morps_field::kernels::Acc256; 3]) {
        let n = lo[0].len();
        let ([w0, a0, b0, k0], [w1, a1, b1, k1]) = (lo.map(|t| &t[..n]), hi.map(|t| &t[..n]));
        for j in 0..n {
            let (dw, da, db) = (w0[j] + w1[j], a0[j] + a1[j], b0[j] + b1[j]);
            let (p0, p1, dd) = (a0[j] * b0[j], a1[j] * b1[j], da * db);
            let v1 = p1 + p0 + dd + k0[j] + k1[j];
            acc[0].mac(w0[j], p0 + k0[j]);
            acc[1].mac(w0[j], dd);
            acc[1].mac(dw, v1);
            acc[2].mac(dw, dd);
        }
    }
}

/// [`RoundTerms`] over a child's views `[A, B, C]`, the weight `μ`'s row
/// factor, shared by every child, already bound and stored to the views'
/// prefix: its halves, split at the second field, read at the pairs'
/// places, zero past the prefix.
struct RowTerms<'a>(&'a [F128], usize);

impl morps_core::kernels::Summand<3, 3> for RowTerms<'_> {
    #[inline]
    fn add(&self, start: usize, lo: [&[F128]; 3], hi: [&[F128]; 3], acc: &mut [morps_field::kernels::Acc256; 3]) {
        let (n, q) = (lo[0].len(), self.1);
        let [a0, b0, c0] = lo;
        let [a1, b1, c1] = hi;
        let w1 = self.0.get(q + start..q + start + n).unwrap_or_else(|| &morps_core::kernels::ZEROS[..n]);
        RoundTerms.add(start, [&self.0[start..start + n], a0, b0, c0], [w1, a1, b1, c1], acc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use morps_core::round::sum_round;
    use morps_core::testing::SplitMix;
    use morps_field::eq_table;

    /// `stripped_many` cut into tasks is the per-rider sum from its
    /// definition: a block past [`morps_core::mle::par_cut`], in a pool of
    /// four, on two children's rows, one rider's block zero on some rows.
    #[test]
    fn stripped_many_in_tasks_is_each_riders_sum() {
        let (nu, l) = (17usize, 16usize);
        let n = 1usize << nu;
        let mut rng = SplitMix(0x57A1);
        let views: Vec<[Vec<F128>; 3]> = (0..2).map(|_| std::array::from_fn(|_| rng.point(n))).collect();
        let p = Prover::direct(n, views.clone(), Mu { rows: vec![F128::ZERO; n], children: vec![F128::ONE, F128::ZERO] });
        let mut point = rng.point(l);
        point[3] = F128::ZERO;
        let (w0, w1) = (Stripped::block(0, 0, nu, &rng.point(l)), Stripped::block(1, 1 << l, nu, &point));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let (got, cut) = pool.install(|| (p.stripped_many(&[&w0, &w1]), morps_core::mle::par_cut(1 << l)));
        assert!(cut, "the block must take the task path");
        let h = n / 2;
        let want = |wt: &Stripped| {
            let t = &views[wt.child];
            let (lo, w) = wt.below(h);
            w.iter().enumerate().fold([F128::ZERO; 3], |s, (i, x)| {
                let j = lo + i;
                let (a0, b0, c0, a1, b1, c1) = (t[0][j], t[1][j], t[2][j], t[0][h + j], t[1][h + j], t[2][h + j]);
                let dd = (a0 + a1) * (b0 + b1);
                let v = [a0 * b0 + c0, a1 * b1 + a0 * b0 + dd + c0 + c1, dd];
                std::array::from_fn(|d| s[d] + *x * v[d])
            })
        };
        assert_eq!(got, vec![want(&w0), want(&w1)]);
    }

    /// **A synthetic child**: `2^ν` rows over a random witness, the first
    /// `n_c` constrained and two ties over the virtual rows; honest unless a
    /// case breaks it.
    struct System {
        nu: usize,
        n_c: usize,
        /// The views' values, `A`, `B`, `C`, row by row.
        views: [Vec<F128>; 3],
        /// Each tie: the rows it reads and their coefficients.
        ties: Vec<Vec<(usize, F128)>>,
    }

    impl System {
        fn honest(seed: u64) -> Self {
            let (nu, n_c) = (5usize, 13usize);
            let n = 1usize << nu;
            let mut rng = SplitMix(seed);
            let (mut a, b) = (rng.point(n), rng.point(n));
            let mut c = vec![F128::ZERO; n];
            // Constrained rows: a committed product (`C` its cell, `A·B`)
            // or a zero row (`A = 0`, `B` anything, `C = 0`).
            for j in 0..n_c {
                if j % 3 == 2 {
                    a[j] = F128::ZERO;
                } else {
                    c[j] = a[j] * b[j];
                }
            }
            // Two ties over the virtual rows: the tie row's `C` is the sum
            // it ties, so the tie holds.
            let mut ties = Vec::new();
            for (tie_row, reads) in [(20usize, vec![14usize, 15, 17]), (27, vec![16, 18, 19, 21])] {
                let coefs: Vec<F128> = rng.point(reads.len());
                let s = reads.iter().zip(&coefs).fold(F128::ZERO, |s, (&r, &k)| s + k * (a[r] * b[r] + c[r]));
                a[tie_row] = F128::ZERO;
                c[tie_row] = s;
                let mut t: Vec<(usize, F128)> = reads.into_iter().zip(coefs).collect();
                t.push((tie_row, F128::ONE));
                ties.push(t);
            }
            Self { nu, n_c, views: [a, b, c], ties }
        }

        fn v(&self, j: usize) -> F128 {
            self.views[0][j] * self.views[1][j] + self.views[2][j]
        }
    }

    /// The run's landing relation at one child, the ties' contraction moved
    /// by `ties_off`.
    fn run(sys: &System, seed: u64, ties_off: F128) -> F128 {
        let mut rng = SplitMix(seed ^ 0xABCD);
        let (tau, tau_tie) = (rng.point(sys.nu), rng.point(1));
        let et = eq_table(&tau_tie);
        let mut mu = prefix_eq_table(&tau, sys.n_c, 1 << sys.nu, F128::ONE);
        for (t, tie) in sys.ties.iter().enumerate() {
            for &(j, k) in tie {
                mu[j] += et[t] * k;
            }
        }
        let mut p = Prover::direct(1 << sys.nu, vec![sys.views.clone()], Mu { rows: mu, children: vec![F128::ONE] });
        let mut sigma = F128::ZERO;
        let mut at = Vec::with_capacity(sys.nu);
        for _ in 0..sys.nu {
            let c = p.round();
            let r = rng.f128();
            sigma = sum_round(&sigma, &c, &r).1;
            p.bind(r);
            at.push(r);
        }
        let r_lsb: Vec<F128> = at.iter().rev().copied().collect();
        let [a, b, c, w] = p.landed();
        let er = eq_table(&r_lsb);
        let ties = sys.ties.iter().enumerate().fold(F128::ZERO, |s, (t, tie)| s + et[t] * tie.iter().fold(F128::ZERO, |u, &(j, k)| u + k * er[j])) + ties_off;
        let prefix = prefix_eq(&tau, &r_lsb, sys.n_c as u64);
        if ties_off.is_zero() {
            assert_eq!(w, prefix + ties, "the landing weight is the closed form's");
        }
        let p = a * b;
        let [prod, land] = landing_relations_direct(&sigma, (&[], &[]), &prefix, &ties, [&a, &b, &c, &p]);
        assert!(prod.is_zero(), "the sent product is the views'");
        land
    }

    /// **A direct run with a stripped rider**: `μ`'s sum zero on the honest
    /// system, and beside it a rider proving `Σ_j W(j)·v_j` for a product
    /// weight with zeroizers on some coordinates and indicators on the rest
    /// — its last claim is the landing's `A·B + C`; a wrong starting claim
    /// fails there.
    #[test]
    fn a_direct_run_and_a_stripped_rider() {
        let sys = System::honest(0x51);
        let n = 1usize << sys.nu;
        let mut rng = SplitMix(0x52);
        let tau = rng.point(sys.nu);
        let mu = prefix_eq_table(&tau, sys.n_c, 1 << sys.nu, F128::ONE);
        // The rider: a zeroizer on coordinates 0..3, the indicator of 1 on
        // coordinate 3 and of 0 on coordinate 4 (rows 8..16).
        let beta = rng.point(3);
        let mut f: Vec<[F128; 2]> = beta.iter().map(|b| [F128::ONE + *b, *b]).collect();
        f.push([F128::ZERO, F128::ONE]);
        f.push([F128::ONE, F128::ZERO]);
        let weight = Stripped::block(0, 8, sys.nu, &beta);
        let full: Vec<F128> = (0..n).map(|j| (0..sys.nu).fold(F128::ONE, |a, k| a * f[k][(j >> k) & 1])).collect();
        let truth = (0..n).fold(F128::ZERO, |s, j| s + full[j] * sys.v(j));
        let ties_free = (0..sys.n_c).fold(F128::ZERO, |s, j| s + mu[j] * sys.v(j));
        assert!(ties_free.is_zero(), "the constrained rows vanish");
        for (claim, ok) in [(truth, true), (truth + F128::ONE, false)] {
            let mut p = Prover::direct(1 << sys.nu, vec![sys.views.clone()], Mu { rows: mu.clone(), children: vec![F128::ONE] });
            assert_eq!(p.stripped_sum(&weight), truth, "the rider's claim is its block's");
            let (mut sigma, mut sigma_r) = (F128::ZERO, claim);
            let mut at = Vec::new();
            for k in 0..sys.nu {
                let c = p.round();
                let g = p.stripped_many(&[&weight])[0];
                let r = rng.f128();
                sigma = sum_round(&sigma, &c, &r).1;
                let b = f[sys.nu - 1 - k][1];
                // The prover's `c₀` is the one the verifier recovers.
                if ok {
                    assert_eq!(g[0], sigma_r + b * (g[1] + g[2]), "c₀");
                }
                sigma_r = stripped_step(&sigma_r, &b, &[g[1], g[2]], &r);
                p.bind(r);
                at.push(r);
            }
            let [a, b, c, w] = p.landed();
            let r_lsb: Vec<F128> = at.iter().rev().copied().collect();
            assert_eq!(w, prefix_eq(&tau, &r_lsb, sys.n_c as u64), "the weight is μ's closed form");
            assert_eq!(sigma, w * (a * b + c), "the zerocheck lands");
            assert_eq!(sigma_r == a * b + c, ok, "the rider lands exactly when its claim is true");
        }
    }

    /// **The run over several children** (`docs/recursion.md` §10.3): their
    /// rows stacked with the child the low bits, one `τ` over the row bits
    /// and the child's, the child bound last; the landing relations over the
    /// children ([`landing_relations_direct`]).
    fn run_children(syss: &[System], seed: u64) -> F128 {
        let (k, nu, n_c) = (syss.len(), syss[0].nu, syss[0].n_c);
        let lg_k = k.trailing_zeros() as usize;
        let mut rng = SplitMix(seed ^ 0x2C0D);
        let tau = rng.point(nu + lg_k);
        let (tau_c, tau_j) = tau.split_at(lg_k);
        let tau_tie = rng.point(1);
        let et = eq_table(&tau_tie);
        let ec = eq_table(tau_c);
        let mut mu1 = prefix_eq_table(tau_j, n_c, 1 << nu, F128::ONE);
        // One system: the ties are the first child's.
        for (t, tie) in syss[0].ties.iter().enumerate() {
            for &(j, kk) in tie {
                mu1[j] += et[t] * kk;
            }
        }
        let views = syss.iter().map(|s| s.views.clone()).collect();
        let mut p = Prover::direct(1 << nu, views, Mu { rows: mu1, children: ec });
        let mut sigma = F128::ZERO;
        let mut at = Vec::new();
        for _ in 0..nu + lg_k {
            let r = rng.f128();
            let c = p.round();
            sigma = sum_round(&sigma, &c, &r).1;
            p.bind(r);
            at.push(r);
        }
        let [r_lsb, r_c] = landing(&at, nu);
        let [a, b, c, _] = p.landed();
        let er = eq_table(&r_lsb);
        let ties = syss[0].ties.iter().enumerate().fold(F128::ZERO, |acc, (t, tie)| acc + et[t] * tie.iter().fold(F128::ZERO, |u, &(j, kk)| u + kk * er[j]));
        let prefix = prefix_eq(tau_j, &r_lsb, n_c as u64);
        let p = a * b;
        let [prod, land] = landing_relations_direct(&sigma, (tau_c, &r_c), &prefix, &ties, [&a, &b, &c, &p]);
        assert!(prod.is_zero(), "the sent product is the views'");
        land
    }

    /// Two distinct children of one system: its ties at the same rows.
    fn two(seed: u64) -> [System; 2] {
        let a = System::honest(seed);
        let mut b = System::honest(seed + 100);
        b.ties = a.ties.clone();
        // Child 1's tie rows hold under the shared ties.
        for tie in &b.ties {
            let (&(row, _), reads) = tie.split_last().expect("a tie row");
            let s = reads.iter().fold(F128::ZERO, |s, &(r, k)| s + k * b.v(r));
            b.views[0][row] = F128::ZERO;
            b.views[2][row] = s;
        }
        [a, b]
    }

    /// **Two distinct children land**, and a lie in either one alone is
    /// refused: a nonzero constrained row and a false tie.
    #[test]
    fn two_children_land_and_either_ones_lie_is_refused() {
        let pair = two(11);
        assert!(run_children(&pair, 11).is_zero(), "an honest pair lands");
        for bad in 0..2 {
            let mut row = two(11);
            row[bad].views[2][4] += F128::ONE;
            assert!(!run_children(&row, 11).is_zero(), "child {bad}'s constrained row");
            let mut tie = two(11);
            tie[bad].views[2][20] += F128::ONE;
            assert!(!run_children(&tie, 11).is_zero(), "child {bad}'s tie");
        }
        // One child is the child's own run, term for term.
        let one = [System::honest(11)];
        assert!(run_children(&one, 11).is_zero(), "one child lands");
    }

    /// **The children's tables and `μ`'s factors are the stacked dense
    /// run**: over four children, every round's sums, a stripped rider's on
    /// each, and the landing are those of the stacked tables (row `(j, c)`
    /// at `(j << lg K) | c`) with `μ` and the rider's weight written out row
    /// by row, folded top first.
    #[test]
    fn the_childrens_tables_are_the_stacked_dense_run() {
        let mut rng = SplitMix(0xFAC7);
        let (k, lg_k, nu) = (4usize, 2usize, 5usize);
        // The row tables stored to a prefix past half the rows.
        let (n, len) = (1usize << nu, (1usize << nu) / 2 + 3);
        let views: Vec<[Vec<F128>; 3]> = (0..k).map(|_| std::array::from_fn(|_| rng.point(len))).collect();
        let (rows, children) = (rng.point(len), rng.point(k));
        let (child, base, point) = (2usize, 8usize, rng.point(3));
        let weight = Stripped::block(child, base, nu, &point);
        // The rider's factors over the stacked coordinates, LSB-first.
        let bit = |b: bool| if b { [F128::ZERO, F128::ONE] } else { [F128::ONE, F128::ZERO] };
        let f: Vec<[F128; 2]> = (0..lg_k)
            .map(|t| bit((child >> t) & 1 == 1))
            .chain((0..nu).map(|u| if u < point.len() { [F128::ONE + point[u], point[u]] } else { bit((base >> u) & 1 == 1) }))
            .collect();
        let mut dense: [Vec<F128>; 4] = std::array::from_fn(|t| {
            let at = |v: &[F128], i: usize| v.get(i / k).copied().unwrap_or(F128::ZERO);
            (0..n * k).map(|i| if t == 0 { children[i % k] * at(&rows, i) } else { at(&views[i % k][t - 1], i) }).collect()
        });
        let mut p = Prover::direct(n, views, Mu { rows, children });
        let v = |d: &[Vec<F128>; 4], j: usize| d[1][j] * d[2][j] + d[3][j];
        let sum = (0..n * k).fold(F128::ZERO, |s, j| s + dense[0][j] * v(&dense, j));
        assert_eq!(p.weighted_sum(), sum, "the weighted sum");
        let full = (0..n * k).fold(F128::ZERO, |s, j| s + (0..nu + lg_k).fold(F128::ONE, |a, b| a * f[b][(j >> b) & 1]) * v(&dense, j));
        assert_eq!(p.stripped_sum(&weight), full, "the rider's claim");
        for m in (0..nu + lg_k).rev() {
            let [w, a, b, c] = &dense;
            let want = morps_core::kernels::round_sums(w.len(), [w.as_slice(), a, b, c], &RoundTerms);
            assert_eq!(p.round(), want, "the round binding coordinate {m}");
            // The rider's round over the stacked tables, its weight dense.
            let h = 1usize << m;
            let low: Vec<F128> = (0..h).map(|j| (0..m).fold(F128::ONE, |x, u| x * f[u][(j >> u) & 1])).collect();
            let mut g = [F128::ZERO; 3];
            for (j, &x) in low.iter().enumerate() {
                let (a0, b0, c0) = (a[j], b[j], c[j]);
                let (da, db, dc) = (a0 + a[h + j], b0 + b[h + j], c0 + c[h + j]);
                g[0] += x * (a0 * b0 + c0);
                g[1] += x * (a0 * db + da * b0 + dc);
                g[2] += x * (da * db);
            }
            assert_eq!(p.stripped_many(&[&weight])[0], g, "the rider's round binding coordinate {m}");
            let r = rng.f128();
            p.bind(r);
            dense.iter_mut().for_each(|t| morps_core::mle::fold_top(t, r));
        }
        assert_eq!(p.landed(), [1, 2, 3, 0].map(|t| dense[t][0]), "the landing");
    }

    /// **Groups of unequal systems are the stacked dense run**
    /// ([`Prover::stacked`]): two children of one system on a prefix past
    /// half the rows and one child of another on a quarter, each group its
    /// own row factor; every round's sums, a stripped rider's on the short
    /// group's child, and the landing are those of the stacked tables (row
    /// `(j, s)` at `(j << 2) | s`, slot `s = c + 2g`, slot 3 empty).
    #[test]
    fn groups_of_unequal_systems_are_the_stacked_dense_run() {
        let mut rng = SplitMix(0x5AC4);
        let (nu, slots) = (5usize, 4usize);
        let n = 1usize << nu;
        let lens = [n / 2 + 3, n / 4];
        let ks = [2usize, 1];
        let groups: Vec<(Vec<[Vec<F128>; 3]>, Mu)> = (0..2)
            .map(|g| {
                let views = (0..ks[g]).map(|_| std::array::from_fn(|_| rng.point(lens[g]))).collect();
                (views, Mu { rows: rng.point(lens[g]), children: rng.point(ks[g]) })
            })
            .collect();
        let (base, point) = (4usize, rng.point(2));
        let weight = Stripped::block(2, base, nu, &point);
        let bit = |b: bool| if b { [F128::ZERO, F128::ONE] } else { [F128::ONE, F128::ZERO] };
        let f: Vec<[F128; 2]> = (0..2)
            .map(|t| bit((2 >> t) & 1 == 1))
            .chain((0..nu).map(|u| if u < point.len() { [F128::ONE + point[u], point[u]] } else { bit((base >> u) & 1 == 1) }))
            .collect();
        let at = |v: &[F128], j: usize| v.get(j).copied().unwrap_or(F128::ZERO);
        let mut dense: [Vec<F128>; 4] = std::array::from_fn(|t| {
            (0..n * slots)
                .map(|i| {
                    let (j, s) = (i / slots, i % slots);
                    let (g, c) = (s / 2, s % 2);
                    let Some(v) = groups[g].0.get(c) else { return F128::ZERO };
                    if t == 0 { groups[g].1.children[c] * at(&groups[g].1.rows, j) } else { at(&v[t - 1], j) }
                })
                .collect()
        });
        let mut p = Prover::stacked(n, groups, None);
        let v = |d: &[Vec<F128>; 4], j: usize| d[1][j] * d[2][j] + d[3][j];
        assert_eq!(p.weighted_sum(), (0..n * slots).fold(F128::ZERO, |s, j| s + dense[0][j] * v(&dense, j)), "the weighted sum");
        let full = (0..n * slots).fold(F128::ZERO, |s, j| s + (0..nu + 2).fold(F128::ONE, |a, b| a * f[b][(j >> b) & 1]) * v(&dense, j));
        assert_eq!(p.stripped_sum(&weight), full, "the rider's claim");
        for m in (0..nu + 2).rev() {
            let [w, a, b, c] = &dense;
            assert_eq!(p.round(), morps_core::kernels::round_sums(w.len(), [w.as_slice(), a, b, c], &RoundTerms), "the round binding coordinate {m}");
            let h = 1usize << m;
            let mut g = [F128::ZERO; 3];
            for j in 0..h {
                let x = (0..m).fold(F128::ONE, |x, u| x * f[u][(j >> u) & 1]);
                let (a0, b0, c0) = (a[j], b[j], c[j]);
                let (da, db, dc) = (a0 + a[h + j], b0 + b[h + j], c0 + c[h + j]);
                g[0] += x * (a0 * b0 + c0);
                g[1] += x * (a0 * db + da * b0 + dc);
                g[2] += x * (da * db);
            }
            assert_eq!(p.stripped_many(&[&weight])[0], g, "the rider's round binding coordinate {m}");
            let r = rng.f128();
            p.bind(r);
            dense.iter_mut().for_each(|t| morps_core::mle::fold_top(t, r));
        }
        assert_eq!(p.landed(), [1, 2, 3, 0].map(|t| dense[t][0]), "the landing");
    }

    /// **Rows whose high half is every child's of the first group, held
    /// once** ([`Prover::stacked`] with a high half), are the run over each
    /// such child's `lo ‖ hi`: every round's sums, a stripped rider's in
    /// each half and on a second group's child, and the landing, the halves
    /// stored to a prefix; at one group and beside a second group of two
    /// children on its own prefix (`docs/business-logic.md` §5.4).
    #[test]
    fn the_halves_are_the_direct_run_over_each_childs_rows() {
        let (nu, len) = (6usize, 23usize);
        let (n, h) = (1usize << nu, 1usize << (nu - 1));
        for groups in [1usize, 2] {
            let mut rng = SplitMix(0x4A1F);
            let lo: Vec<[Vec<F128>; 3]> = (0..2).map(|_| std::array::from_fn(|_| rng.point(len))).collect();
            let hi: [Vec<F128>; 3] = std::array::from_fn(|_| rng.point(len));
            let (mu_lo, mu_hi, children) = (rng.point(len), rng.point(len), rng.point(2));
            let join = |l: &[F128], u: &[F128]| [l, &vec![F128::ZERO; h - len][..], u].concat();
            let full = lo.iter().map(|t| std::array::from_fn(|k| join(&t[k], &hi[k]))).collect();
            let other = (groups > 1)
                .then(|| ((0..2).map(|_| std::array::from_fn(|_| rng.point(h - 5))).collect(), Mu { rows: rng.point(h - 5), children: rng.point(2) }));
            let mut d =
                Prover::stacked(n, std::iter::once((full, Mu { rows: join(&mu_lo, &mu_hi), children: children.clone() })).chain(other.clone()).collect(), None);
            let mut p = Prover::stacked(n, std::iter::once((lo, Mu { rows: mu_lo, children })).chain(other).collect(), Some((hi, mu_hi)));
            assert_eq!(p.weighted_sum(), d.weighted_sum());
            let riders = [
                Stripped::block(1, 8, nu, &rng.point(3)),
                Stripped::block(0, h + 16, nu, &rng.point(2)),
                Stripped::block(2 * groups - 1, 4, nu, &rng.point(2)),
            ];
            let riders: Vec<&Stripped> = riders.iter().collect();
            for _ in 0..nu + groups {
                assert_eq!(p.round(), d.round());
                assert_eq!(p.stripped_many(&riders), d.stripped_many(&riders));
                let r = rng.point(1)[0];
                p.bind(r);
                d.bind(r);
            }
            assert_eq!(p.landed(), d.landed());
        }
    }

    #[test]
    fn the_prefix_sum_is_its_closed_form() {
        let mut rng = SplitMix(7);
        for nu in 0..6usize {
            let (tau, r) = (rng.point(nu), rng.point(nu));
            let (et, er) = (eq_table(&tau), eq_table(&r));
            for n in 0..=(1u64 << nu) + 1 {
                let want = (0..(n as usize).min(1 << nu)).fold(F128::ZERO, |s, j| s + et[j] * er[j]);
                assert_eq!(prefix_eq(&tau, &r, n), want, "ν = {nu}, n = {n}");
            }
        }
    }

    #[test]
    fn an_honest_child_lands() {
        for seed in 1..4 {
            let sys = System::honest(seed);
            assert!(run(&sys, seed, F128::ZERO).is_zero(), "seed {seed}");
        }
    }

    #[test]
    fn a_nonzero_constrained_row_is_refused() {
        let mut sys = System::honest(2);
        sys.views[2][4] += F128::ONE;
        assert!(!sys.v(4).is_zero());
        assert!(!run(&sys, 2, F128::ZERO).is_zero());
    }

    #[test]
    fn a_false_tie_is_refused() {
        let mut sys = System::honest(3);
        // The tie row's value moves, and the rows it ties do not.
        sys.views[2][20] += F128::ONE;
        assert!(!run(&sys, 3, F128::ZERO).is_zero());
    }

    #[test]
    fn a_moved_tie_contraction_is_refused() {
        let sys = System::honest(6);
        assert!(!run(&sys, 6, F128::ONE).is_zero());
    }

    /// **`P` is checked**: a sent product other than `A·B` breaks the first
    /// relation whatever the second does.
    #[test]
    fn a_false_product_is_refused() {
        let mut rng = SplitMix(0x5C16);
        let [a, b, c, sigma, prefix, ties] = [(); 6].map(|_| rng.f128());
        let p = a * b + F128::ONE;
        let [prod, _] = landing_relations_direct(&sigma, (&[], &[]), &prefix, &ties, [&a, &b, &c, &p]);
        assert!(!prod.is_zero());
    }

    #[test]
    fn a_virtual_row_is_free() {
        // A virtual row no tie reads may be anything.
        let mut sys = System::honest(8);
        sys.views[0][31] += F128::ONE;
        assert!(run(&sys, 8, F128::ZERO).is_zero());
    }
}
